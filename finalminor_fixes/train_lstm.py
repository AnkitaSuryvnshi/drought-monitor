"""Step 4b (Tier 2): one global LSTM for all districts. Needs: torch.
Run:  python train_lstm.py      -> data/lstm_predictions.csv"""
import numpy as np
import torch
import torch.nn as nn
from ml_common import *

torch.manual_seed(42)
np.random.seed(42)

p = load_panel()
Xw, Y, t_ends = build_windows(p)
S, N, W, F = Xw.shape
sp = split_masks(p, t_ends)
print(f"Districts: {N} | windows: {S} | train/val/test time steps: "
      f"{sp['train'].sum()}/{sp['val'].sum()}/{sp['test'].sum()}")


def flat(mask):
    x, y = Xw[mask].reshape(-1, W, F), Y[mask].reshape(-1)
    keep = ~np.isnan(y)
    return torch.tensor(x[keep]), torch.tensor(y[keep])


class LSTMNet(nn.Module):
    def __init__(self, f, h=64):
        super().__init__()
        self.lstm = nn.LSTM(f, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def predict(model, mask):
    model.eval()
    x = torch.tensor(Xw[mask].reshape(-1, W, F))
    with torch.no_grad():
        out = torch.cat([model(x[i:i + 4096]) for i in range(0, len(x), 4096)])
    return out.numpy().reshape(-1, N)


x_tr, y_tr = flat(sp["train"])
x_va, y_va = flat(sp["val"])
model = LSTMNet(F)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
best, best_state, bad, PATIENCE = 1e9, None, 0, 6

for epoch in range(1, 61):
    model.train()
    perm = torch.randperm(len(x_tr))
    for i in range(0, len(perm), 1024):
        b = perm[i:i + 1024]
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x_tr[b]), y_tr[b])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        val_rmse = float(torch.sqrt(nn.functional.mse_loss(model(x_va), y_va)))
    print(f"epoch {epoch:2d}  val RMSE {val_rmse:.4f}")
    if val_rmse < best - 1e-4:
        best, bad = val_rmse, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE:
            break

model.load_state_dict(best_state)
pred = predict(model, sp["test"])
print("\nLSTM test (2022-2023):", {k: round(v, 4) if k != "n" else v for k, v in metrics(Y[sp["test"]], pred).items()})

import os
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/lstm.pt")
predictions_frame(p, t_ends[sp["test"]], pred, "pred_lstm").to_csv("data/lstm_predictions.csv", index=False)
print("Saved data/lstm_predictions.csv")
