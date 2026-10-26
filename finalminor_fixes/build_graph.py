"""Step 4a: district neighbour graph (for the GNN) + light GeoJSON (for the dashboard map).
Needs: geopandas.   Run once:  python build_graph.py"""
import numpy as np
import geopandas as gpd
from district_keys import add_district_id

SHP = "data/shapefile/india_districts/2011_Dist.shp"

g = gpd.read_file(SHP).rename(columns={"ST_NM": "state", "DISTRICT": "district"})[["state", "district", "geometry"]]
g = add_district_id(g)
g["geometry"] = g.geometry.make_valid()
g = g.dissolve(by="district_id", as_index=False).reset_index(drop=True)   # one polygon per district_id
if g.crs is not None and g.crs.to_epsg() != 4326:
    g = g.to_crs(4326)
ids = g["district_id"].tolist()
N = len(ids)
print("Districts (polygons):", N)

# neighbours = polygons that touch / intersect
left = g[["geometry"]]
j = gpd.sjoin(left, left, how="inner", predicate="intersects")
adj = np.zeros((N, N), dtype=np.float32)
adj[j.index.to_numpy(), j["index_right"].to_numpy()] = 1.0
np.fill_diagonal(adj, 0.0)

# islands (Andaman, Lakshadweep ...) touch nobody: link them to their 2 nearest districts
iso = np.where(adj.sum(1) == 0)[0]
if len(iso):
    cen = g.to_crs(3857).geometry.centroid
    xy = np.c_[cen.x.to_numpy(), cen.y.to_numpy()]
    for i in iso:
        d = np.linalg.norm(xy - xy[i], axis=1)
        d[i] = np.inf
        for k in np.argsort(d)[:2]:
            adj[i, k] = adj[k, i] = 1.0
    print(f"Linked {len(iso)} isolated districts to nearest neighbours")

adj = np.maximum(adj, adj.T)
print(f"Edges: {int(adj.sum() // 2)} | avg neighbours: {adj.sum(1).mean():.1f}")
np.savez("data/district_graph.npz", ids=np.array(ids), adj=adj)

simple = g.copy()
simple["geometry"] = simple.geometry.simplify(0.01, preserve_topology=True)
simple[["district_id", "state", "district", "geometry"]].to_file("data/districts_simplified.geojson", driver="GeoJSON")
print("Saved data/district_graph.npz and data/districts_simplified.geojson")
