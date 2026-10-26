import geopandas as gpd
import ee

# Initialize GEE
ee.Initialize(project='my-finalyear-project-507913')

# Load shapefile
districts = gpd.read_file("data/shapefile/india_districts/2011_Dist.shp")

# Pick a district dynamically (this will later come from your dashboard dropdown)
state_name = "Madhya Pradesh"
district_name = "Bhopal"

selected = districts[
    (districts['ST_NM'] == state_name) &
    (districts['DISTRICT'] == district_name)
]

if selected.empty:
    print("District not found — check spelling/case in ST_NM and DISTRICT columns")
else:
    # Convert district geometry to Earth Engine format
    geom = selected.geometry.iloc[0]
    ee_geom = ee.Geometry(geom.__geo_interface__)

    # Query NDVI for this district's actual boundary
    collection = (ee.ImageCollection('MODIS/061/MOD13Q1')
                  .filterDate('2024-01-01', '2024-03-01')
                  .select('NDVI'))

    image = collection.mean()
    ndvi_result = image.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=ee_geom,
        scale=250,
        maxPixels=1e9
    ).getInfo()

    print(f"NDVI for {district_name}, {state_name}:", ndvi_result)