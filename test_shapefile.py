import geopandas as gpd

districts = gpd.read_file("data/shapefile/india_districts/2011_Dist.shp")
print(districts.columns.tolist())
print(districts.head())
print("Total districts:", len(districts))