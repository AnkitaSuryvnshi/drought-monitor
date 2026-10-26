"""Step 4c (Tier 3): Graph Neural Network (2-layer GCN) over the district neighbour graph.
Pure PyTorch (no torch-geometric needed). Needs: torch, data/district_graph.npz.
Run:  python train_gnn.py               -> data/gnn_predictions.csv
      python train_gnn.py --no-graph    -> same model WITHOUT neighbours (ablation for the report)"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from ml_common import *

USE_GRAPH = "--no-graph" not in sys.argv
tag = "gnn" if USE_GRAPH else "gnn_nograph"
torch.manual_seed(42)
np.random.seed(42)

p = load_panel()
Xw, Y, t_ends = build_windows(p)
S, N, W, F = Xw.shape
sp = split_masks(p, t_ends)

gz = np.load("data/district_graph.npz")
g_ids = [str(x) for x in gz["ids"]]
missing = sorted(set(p.ids) - set(g_ids))
if missing:
    raise SystemExit(f"{len(missing)} districts have no polygon (e.g. {missing[:5]}). Fix names first.")
pos = {d: i for i, d in enumerate(g_ids)}
order = [pos[d] for d in p.ids]
adj = gz["adj"][np.ix_(order, order)]
if not USE_GRAPH:
    adj = np.zeros_like(adj)
A = adj + np.eye(N, dtype=np.float32)                    # add self-loops
deg = A.sum(1)
a_hat = torch.tensor(A / np.sqrt(deg[:, None] * deg[None, :]), dtype=torch.float32)  # D^-1/2 A D^-1/2
print(f"{tag}: nodes {N}, avg neighbours {adj.sum(1).mean():.1f}, windows {S}")

x_all = torch.tensor(Xw.reshape(S, N, W * F))
y_all = torch.tensor(Y)


class GCN(nn.Module):
    def __init__(self, fin, h=64, p=0.2):
        super().__init__()
        self.w1, self.w2 = nn.Linear(fin, h), nn.Linear(h, h)
        self.skip, self.out, self.drop = nn.Linear(fin, h), nn.Linear(h, 1), nn.Dropout(p)

    def forward(self, x, a):                              # x (B,N,fin), a (N,N)
        h = torch.relu(torch.matmul(a, self.w1(x)))       # aggregate neighbours
        h = self.drop(h)
        h = torch.relu(torch.matmul(a, self.w2(h))) + torch.relu(self.skip(x))
        return self.out(h).squeeze(-1)                    # (B,N)


def masked_mse(pred, y):
    m = ~torch.isnan(y)
    return ((pred[m] - y[m]) ** 2).mean()


def predict(model, idx):
    model.eval()
    with torch.no_grad():
        return model(x_all[torch.as_tensor(idx)], a_hat).numpy()


model = GCN(W * F)
opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
tr, va, te = (np.where(sp[k])[0] for k in ("train", "val", "test"))
best, best_state, bad, PATIENCE = 1e9, None, 0, 25

for epoch in range(1, 301):
    model.train()
    np.random.shuffle(tr)
    for i in range(0, len(tr), 16):
        b = torch.as_tensor(tr[i:i + 16])
        opt.zero_grad()
        loss = masked_mse(model(x_all[b], a_hat), y_all[b])
        loss.backward()
        opt.step()
    val_rmse = float(torch.sqrt(masked_mse(torch.tensor(predict(model, va)), y_all[va])))
    if epoch % 10 == 0:
        print(f"epoch {epoch:3d}  val RMSE {val_rmse:.4f}")
    if val_rmse < best - 1e-4:
        best, bad = val_rmse, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE:
            print(f"early stop at epoch {epoch}")
            break

model.load_state_dict(best_state)
pred = predict(model, te)
print(f"\n{tag} test (2022-2023):", {k: round(v, 4) if k != "n" else v for k, v in metrics(Y[te], pred).items()})

os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), f"models/{tag}.pt")
predictions_frame(p, t_ends[te], pred, f"pred_{tag}").to_csv(f"data/{tag}_predictions.csv", index=False)
print(f"Saved data/{tag}_predictions.csv")
