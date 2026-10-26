"""Fetch any NEW months from Google Earth Engine and append them to the cleaned CSV files.

Works on your laptop (after `earthengine authenticate`) and on GitHub Actions (service account).
Environment variables:
  EE_PROJECT          your Google Cloud project id (required)
  EE_DISTRICTS_ASSET  asset path, e.g. users/yourname/india_districts (required)
  EE_KEY_JSON         service-account key JSON text (only for automatic runs; leave unset on your laptop)
Run:  python update_latest.py
"""
import json, os, sys
import pandas as pd
import ee
from district_keys import add_district_id

PROJECT = os.environ.get("EE_PROJECT")
ASSET = os.environ.get("EE_DISTRICTS_ASSET")
KEY_JSON = os.environ.get("EE_KEY_JSON")
if not PROJECT or not ASSET:
    sys.exit("Set EE_PROJECT and EE_DISTRICTS_ASSET first.")

if KEY_JSON:
    info = json.loads(KEY_JSON)
    ee.Initialize(ee.ServiceAccountCredentials(info["client_email"], key_data=KEY_JSON), project=PROJECT)
else:
    ee.Initialize(project=PROJECT)

districts = ee.FeatureCollection(ASSET)
KEY = ["state", "district", "year", "month"]
RAIN_F = "data/rainfall_district_clean_ALLINDIA.csv"
NDVI_F = "data/ndvi_district_clean_ALLINDIA.csv"
ERA_F = "data/climate_era5_monthly.csv"


def last_month(path):
    d = pd.read_csv(path, usecols=["year", "month"])
    return int(d["year"].max()), int(d.loc[d["year"] == d["year"].max(), "month"].max())


def next_months(last, until):
    y, m = last
    out = []
    while True:
        m += 1
        if m == 13:
            y, m = y + 1, 1
        if (y, m) > until:
            return out
        out.append((y, m))


def to_frame(fc, props, rename):
    rows = [f["properties"] for f in fc.getInfo()["features"]]
    d = pd.DataFrame(rows)
    d = d.rename(columns={"ST_NM": "state", "DISTRICT": "district", **rename})
    return d


def reduce(img, scale):
    return img.reduceRegions(collection=districts, reducer=ee.Reducer.mean(), scale=scale, tileScale=8)


def latest_complete_month(collection, band_day_based):
    """Newest (year, month) that has data. For daily data the month must be fully covered."""
    last = collection.sort("system:time_start", False).first().get("system:time_start").getInfo()
    dt = pd.to_datetime(int(last), unit="ms")
    if band_day_based:
        return (dt.year, dt.month) if dt.is_month_end else (dt.year, dt.month - 1) if dt.month > 1 else (dt.year - 1, 12)
    return dt.year, dt.month


def add_rows(new, path, value_cols):
    if new.empty:
        print("   nothing new")
        return
    old = pd.read_csv(path)
    out = pd.concat([old, new], ignore_index=True)
    out = out.drop_duplicates(subset=["state", "district", "year", "month"], keep="last")
    out.sort_values(["state", "district", "year", "month"]).to_csv(path, index=False)
    print(f"   added {len(new)} rows, file now {len(out)} rows")


# ---------------- rainfall (CHIRPS) ----------------
print("Rainfall")
chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
until = latest_complete_month(chirps, True)
todo = next_months(last_month(RAIN_F), until)
print("   months to fetch:", todo)
frames = []
for y, m in todo:
    s = ee.Date.fromYMD(y, m, 1)
    img = chirps.filterDate(s, s.advance(1, "month")).sum().rename("rainfall_mm")
    d = to_frame(reduce(img, 5566), ["rainfall_mm"], {"mean": "rainfall_mm"})
    d["year"], d["month"] = y, m
    frames.append(d[KEY + ["rainfall_mm"]])
add_rows(pd.concat(frames) if frames else pd.DataFrame(), RAIN_F, ["rainfall_mm"])

# ---------------- NDVI (MODIS) ----------------
print("NDVI")
modis = ee.ImageCollection("MODIS/061/MOD13A3").select("NDVI")
# Cropland mask: same rule as gee_ndvi_cropland.js (cropland or cropland mosaic in >= half of 2005-2020)
_lc = ee.ImageCollection("MODIS/061/MCD12Q1").filterDate("2005-01-01", "2021-01-01").select("LC_Type1")
_isCrop = _lc.map(lambda im: im.eq(12).Or(im.eq(14)))
CROP_MASK = _isCrop.mean().gte(0.5).selfMask()
until = latest_complete_month(modis, False)
todo = next_months(last_month(NDVI_F), until)
print("   months to fetch:", todo)
frames = []
for y, m in todo:
    s = ee.Date.fromYMD(y, m, 1)
    img = modis.filterDate(s, s.advance(1, "month")).mean().multiply(0.0001).updateMask(CROP_MASK).rename("ndvi")
    d = to_frame(reduce(img, 1000), ["ndvi"], {"mean": "ndvi"})
    d["year"], d["month"] = y, m
    frames.append(d.dropna(subset=["ndvi"])[KEY + ["ndvi"]])
add_rows(pd.concat(frames) if frames else pd.DataFrame(), NDVI_F, ["ndvi"])

# ---------------- ERA5-Land ----------------
print("ERA5-Land")
era = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
bands = ["temperature_2m", "potential_evaporation_sum", "total_evaporation_sum",
         "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2"]
until = latest_complete_month(era, False)
todo = next_months(last_month(ERA_F), until)
print("   months to fetch:", todo)
frames = []
for y, m in todo:
    s = ee.Date.fromYMD(y, m, 1)
    img = era.filterDate(s, s.advance(1, "month")).select(bands).mean()
    fc = img.reduceRegions(collection=districts, reducer=ee.Reducer.mean(), scale=11132, tileScale=8)
    d = to_frame(fc, bands, {})
    d["year"], d["month"] = y, m
    frames.append(d)
if frames:
    e = pd.concat(frames)
    c = e[KEY].copy()
    c["temp_c"] = e["temperature_2m"] - 273.15
    c["pet_mm"] = -e["potential_evaporation_sum"] * 1000
    c["et_mm"] = -e["total_evaporation_sum"] * 1000
    c["soil_moist_top"] = e["volumetric_soil_water_layer_1"]
    c["soil_moist_deep"] = e["volumetric_soil_water_layer_2"]
    c = add_district_id(c)
    old = pd.read_csv(ERA_F)
    out = pd.concat([old, c], ignore_index=True).drop_duplicates(subset=["district_id", "year", "month"], keep="last")
    out.sort_values(["district_id", "year", "month"]).to_csv(ERA_F, index=False)
    print(f"   added {len(c)} rows")
else:
    print("   nothing new")
print("Done fetching.")