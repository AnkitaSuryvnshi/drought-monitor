import os, shutil
import numpy as np
import pandas as pd
from district_keys import add_district_id

G = "data/gee/"
KEY = ["state", "district", "year", "month"]


def load(name):
    d = pd.read_csv(G + name).rename(columns={"ST_NM": "state", "DISTRICT": "district"})
    d["year"], d["month"] = d["year"].astype(int), d["month"].astype(int)
    return d


def compare_with_old(new, old_path, col):
    if not os.path.exists(old_path):
        return
    old = pd.read_csv(old_path)
    both = add_district_id(new).merge(add_district_id(old), on=["district_id", "year", "month"],
                                      suffixes=("_new", "_old"))
    both = both.dropna(subset=[col + "_new", col + "_old"])
    if len(both):
        print(f"   check vs old file: {len(both)} matching district-months, "
              f"correlation {both[col + '_new'].corr(both[col + '_old']):.3f}")


def save_with_backup(new, path, col):
    bak = path.replace(".csv", "_2015_2023_backup.csv")
    if os.path.exists(path) and not os.path.exists(bak):
        shutil.copy(path, bak)
    compare_with_old(new, bak if os.path.exists(bak) else path, col)
    new.sort_values(KEY).to_csv(path, index=False)


rain = load("rain_2001_2026.csv")[KEY + ["rainfall_mm"]]
print("Rainfall:", rain.shape, "| missing:", int(rain["rainfall_mm"].isna().sum()))
save_with_backup(rain, "data/rainfall_district_clean_ALLINDIA.csv", "rainfall_mm")

ndvi = load("ndvi_2001_2026.csv")[KEY + ["NDVI"]].rename(columns={"NDVI": "ndvi"})
print("NDVI:", ndvi.shape, "| missing:", int(ndvi["ndvi"].isna().sum()))
save_with_backup(ndvi.dropna(subset=["ndvi"]), "data/ndvi_district_clean_ALLINDIA.csv", "ndvi")

e = load("era5_2001_2026.csv")
c = e[KEY].copy()
c["temp_c"] = e["temperature_2m"] - 273.15
c["pet_mm"] = -e["potential_evaporation_sum"] * 1000
c["et_mm"] = -e["total_evaporation_sum"] * 1000
c["soil_moist_top"] = e["volumetric_soil_water_layer_1"]
c["soil_moist_deep"] = e["volumetric_soil_water_layer_2"]
c = add_district_id(c)
c.to_csv("data/climate_era5_monthly.csv", index=False)
print("ERA5 climate:", c.shape, "| districts:", c["district_id"].nunique())
print(c[["temp_c", "pet_mm", "et_mm", "soil_moist_top"]].describe().loc[["min", "mean", "max"]].round(2).to_string())