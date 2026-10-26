"""Step 4f: join drought results to district polygons for a QGIS choropleth. Needs: geopandas.
  python export_for_qgis.py 2023 --month 8   -> one month
  python export_for_qgis.py 2023             -> whole-year mean (CDI) and worst month (CDI_min)
Output: data/qgis/drought_<period>.gpkg   (open in QGIS: Layer > Add Layer > Vector)"""
import argparse
import os
import numpy as np
import pandas as pd
import geopandas as gpd
from district_keys import add_district_id

ap = argparse.ArgumentParser()
ap.add_argument("year", type=int, nargs="?")
ap.add_argument("--month", type=int)
a = ap.parse_args()

df = pd.read_csv("data/composite_drought_index.csv")
year = a.year or int(df["year"].max())
sel = df[df["year"] == year]
if a.month:
    sel = sel[sel["month"] == a.month]
label = f"{year}_{a.month:02d}" if a.month else f"{year}_annual"
if sel.empty:
    raise SystemExit("No data for that period")

agg = sel.groupby("district_id").agg(CDI=("CDI", "mean"), CDI_min=("CDI", "min"), CDI2=("CDI2", "mean"),
                                     SPI=("SPI", "mean"), VCI=("VCI", "mean"), GWSI=("GWSI", "mean")).reset_index()
c = agg["CDI"].to_numpy()
agg["category"] = np.select([c <= -2.0, c <= -1.5, c <= -1.0, c < 1.0],
                            ["Extreme drought", "Severe drought", "Moderate drought", "Near normal"], default="Wet")
agg.loc[np.isnan(c), "category"] = "No data"
agg["cat_rank"] = agg["category"].map({"No data": 0, "Extreme drought": 1, "Severe drought": 2,
                                       "Moderate drought": 3, "Near normal": 4, "Wet": 5})

g = gpd.read_file("data/shapefile/india_districts/2011_Dist.shp").rename(columns={"ST_NM": "state", "DISTRICT": "district"})
g = add_district_id(g[["state", "district", "geometry"]])
g["geometry"] = g.geometry.make_valid()
g = g.dissolve(by="district_id", as_index=False).merge(agg, on="district_id", how="left")

os.makedirs("data/qgis", exist_ok=True)
out = f"data/qgis/drought_{label}.gpkg"
g.to_file(out, layer="drought", driver="GPKG")
print(f"Saved {out}  ({len(g)} districts, {int(g['CDI'].isna().sum())} without data)")
print(g["category"].value_counts(dropna=False).to_string())
