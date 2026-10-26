import ee

# Initialize with your project
ee.Initialize(project='my-finalyear-project-507913')

# Quick test: get NDVI for a small region (Bhopal area) for a recent date range
point = ee.Geometry.Point([77.4126, 23.2599])  # Bhopal coordinates

collection = (ee.ImageCollection('MODIS/061/MOD13Q1')
              .filterDate('2024-01-01', '2024-03-01')
              .select('NDVI'))

image = collection.mean()
ndvi_value = image.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=point.buffer(1000),
    scale=250
).getInfo()

print("NDVI test result:", ndvi_value)