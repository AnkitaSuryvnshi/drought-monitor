import os
import time
import ee
import geopandas as gpd
import pandas as pd

# 1. Initialize Google Earth Engine
ee.Initialize(project="my-finalyear-project-507913")

# 2. Setup paths and parameters
OUTPUT_CSV = "data/rainfall_district_clean_ALLINDIA.csv"
districts = gpd.read_file("data/shapefile/india_districts/2011_Dist.shp")
all_states = sorted(districts["ST_NM"].unique())
years = range(2015, 2024)
months = range(1, 13)

print(f"Total states: {len(all_states)}, Total districts: {len(districts)}")

# 3. Check for existing progress to allow seamless resuming
processed_keys = set()

if os.path.exists(OUTPUT_CSV):
    existing_df = pd.read_csv(OUTPUT_CSV)
    if not existing_df.empty and {"state", "year", "month"}.issubset(
        existing_df.columns
    ):
        # Store (state, year, month) combinations that are already saved
        processed_keys = set(
            zip(existing_df["state"], existing_df["year"], existing_df["month"])
        )
        print(
            f"Found existing progress file. Loaded {len(processed_keys)} unique state-month tasks already completed."
        )
else:
    # Ensure destination directory exists
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

# 4. Main processing loop
for state_name in all_states:
    state_districts = districts[districts["ST_NM"] == state_name]

    # Convert state geometries once to minimize overhead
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
            # Skip if this specific state + year + month is already done
            if (state_name, year, month) in processed_keys:
                continue

            start = f"{year}-{month:02d}-01"
            end = (
                f"{year+1}-01-01"
                if month == 12
                else f"{year}-{month+1:02d}-01"
            )

            collection = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(
                start, end
            )

            monthly_total = collection.select("precipitation").sum()

            stats = monthly_total.reduceRegions(
                collection=fc,
                reducer=ee.Reducer.mean(),
                scale=5000,
                tileScale=4,
            )

            batch_results = []
            try:
                data = stats.getInfo()
                for feature in data["features"]:
                    batch_results.append(
                        {
                            "state": feature["properties"]["state"],
                            "district": feature["properties"]["district"],
                            "year": year,
                            "month": month,
                            "rainfall_mm": feature["properties"].get("mean"),
                        }
                    )

                # Immediately append batch results to the CSV to avoid data loss
                if batch_results:
                    batch_df = pd.DataFrame(batch_results)
                    file_exists = os.path.exists(OUTPUT_CSV)
                    batch_df.to_csv(
                        OUTPUT_CSV,
                        mode="a",
                        index=False,
                        header=not file_exists,
                    )

                    # Mark as processed in-memory
                    processed_keys.add((state_name, year, month))

                print(f"Saved: {state_name} | {year}-{month:02d}")

            except Exception as e:
                print(f"Failed {state_name} {year}-{month:02d}: {e}")

            time.sleep(0.3)

    print(f"Completed state processing for: {state_name}")

print("\nProcessing complete or up to date.")