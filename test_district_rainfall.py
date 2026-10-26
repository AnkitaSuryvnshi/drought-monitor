import geopandas as gpd
import ee

# Initialize GEE
ee.Initialize(project='my-finalyear-project-507913')

# Load shapefile
districts = gpd.read_file("data/shapefile/india_districts/2011_Dist.shp")

# Pick a district dynamically (same as before)
state_name = "Madhya Pradesh"
district_name = "Bhopal"

selected = districts[
    (districts['ST_NM'] == state_name) &
    (districts['DISTRICT'] == district_name)
]

if selected.empty:
    print("District not found — check spelling/case in ST_NM and DISTRICT columns")
else:
    geom = selected.geometry.iloc[0]
    ee_geom = ee.Geometry(geom.__geo_interface__)

    # CHIRPS daily rainfall — sum over a date range to get total rainfall
    collection = (ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
                  .filterDate('2024-01-01', '2024-03-01')
                  .select('precipitation'))

    total_rainfall_image = collection.sum()  # sum daily values = total rainfall for the period

    rainfall_result = total_rainfall_image.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=ee_geom,
        scale=5000,  # CHIRPS native resolution is ~5.5km
        maxPixels=1e9
    ).getInfo()

    print(f"Total rainfall for {district_name}, {state_name} (Jan-Feb 2024):", rainfall_result, "mm")