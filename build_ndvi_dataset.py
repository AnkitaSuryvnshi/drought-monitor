import os
import time
import ee
import geopandas as gpd
import pandas as pd

# 1. Initialize Earth Engine
ee.Initialize(project="my-finalyear-project-507913")

OUTPUT_FILE = "data/ndvi_district_clean_ALLINDIA.csv"
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

districts = gpd.read_file("data/shapefile/india_districts/2011_Dist.shp")
all_states = sorted(districts["ST_NM"].unique())
print(f"Total states: {len(all_states)}, Total districts: {len(districts)}")

# 2. Track granular completed tasks (state, year, month)
processed_keys = set()

if os.path.exists(OUTPUT_FILE):
    existing_df = pd.read_csv(OUTPUT_FILE)
    if not existing_df.empty and {"state", "year", "month"}.issubset(
        existing_df.columns
    ):
        processed_keys = set(
            zip(
                existing_df["state"],
                existing_df["year"],
                existing_df["month"],
            )
        )
        print(
            f"Resuming — already completed {len(processed_keys)} state-month tasks."
        )
else:
    print("No existing progress found — starting fresh.")

years = range(2015, 2024)
months = range(1, 13)

# 3. Processing Loop
for state_name in all_states:
    state_districts = districts[districts["ST_NM"] == state_name]

    # Earth Engine FeatureCollection setup
    features = []
    for idx, row in state_districts.iterrows():
        geom = ee.Geometry(row.geometry.__geo_interface__)
        feat = ee.Feature(
            geom, {"district": row["DISTRICT"], "state": row["ST_NM"]}
        )
        features.append(feat)

    fc = ee.FeatureCollection(features)

    for year in years:
        for month in months:
            # Skip if this specific month-year task is already completed
            if (state_name, year, month) in processed_keys:
                continue

            start = f"{year}-{month:02d}-01"
            end = (
                f"{year+1}-01-01"
                if month == 12
                else f"{year}-{month+1:02d}-01"
            )

            collection = (
                ee.ImageCollection("MODIS/061/MOD13Q1")
                .filterDate(start, end)
                .select("NDVI")
            )

            monthly_mean = collection.mean()

            # Using 500m scale for optimal Earth Engine API performance at district level
            stats = monthly_mean.reduceRegions(
                collection=fc, reducer=ee.Reducer.mean(), scale=500, tileScale=4
            )

            batch_results = []
            try:
                data = stats.getInfo()
                for feature in data["features"]:
                    ndvi_raw = feature["properties"].get("mean")
                    ndvi_scaled = (
                        ndvi_raw / 10000 if ndvi_raw is not None else None
                    )
                    batch_results.append(
                        {
                            "state": feature["properties"]["state"],
                            "district": feature["properties"]["district"],
                            "year": year,
                            "month": month,
                            "ndvi": ndvi_scaled,
                        }
                    )

                # Save immediately to CSV in append mode
                if batch_results:
                    batch_df = pd.DataFrame(batch_results)
                    file_exists = os.path.exists(OUTPUT_FILE)
                    batch_df.to_csv(
                        OUTPUT_FILE,
                        mode="a",
                        index=False,
                        header=not file_exists,
                    )
                    processed_keys.add((state_name, year, month))

                print(f"Saved: {state_name} | {year}-{month:02d}")

            except Exception as e:
                print(f"Failed {state_name} {year}-{month:02d}: {e}")

            time.sleep(0.3)

    print(f"Finished checks/processing for state: {state_name}")

print(f"\nAll done! Clean output saved to: {OUTPUT_FILE}")