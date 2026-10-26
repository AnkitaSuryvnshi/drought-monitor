import pandas as pd
import numpy as np
from district_keys import add_district_id

df = add_district_id(pd.read_csv("data/ndvi_district_clean_ALLINDIA.csv"))

before = len(df)
df = df.drop_duplicates(['district_id', 'year', 'month']).reset_index(drop=True)
print(f"Dropped {before - len(df)} duplicate rows | districts (state+district): {df['district_id'].nunique()}")
print("Loaded shape:", df.shape)
print(df.head())


def calculate_vci_for_group(group):
    """VCI: (NDVI - NDVI_min) / (NDVI_max - NDVI_min) * 100
    Standard formula — scales NDVI between historical min/max for that district+month."""
    group = group.copy()
    ndvi_min = group['ndvi'].min()
    ndvi_max = group['ndvi'].max()

    if ndvi_max == ndvi_min or len(group) < 3:
        group['VCI'] = np.nan
        return group

    group['VCI'] = ((group['ndvi'] - ndvi_min) / (ndvi_max - ndvi_min)) * 100
    return group


# FIX: group by district_id (state+district), not district name alone
results = []
for (district_id, month), group in df.groupby(['district_id', 'month']):
    results.append(calculate_vci_for_group(group))

df_vci = pd.concat(results, ignore_index=True)

print("\nColumns:", df_vci.columns.tolist())
print(df_vci.head(20))
print("\nVCI value range:", df_vci['VCI'].min(), "to", df_vci['VCI'].max())
print("\nVegetation stress classification (standard VCI ranges):")
print("  VCI < 10          : Extreme vegetation stress/drought")
print("  10-20             : Severe stress")
print("  20-35             : Moderate stress")
print("  35-50             : Fair condition")
print("  50 and above      : Good/healthy vegetation")

df_vci.to_csv("data/ndvi_with_vci.csv", index=False)
print("\nSaved to data/ndvi_with_vci.csv")

sample_id = df_vci['district_id'].iloc[0]
print(f"\nSample VCI trend for {sample_id}:")
print(df_vci[df_vci['district_id'] == sample_id][['year', 'month', 'ndvi', 'VCI']].sort_values(['year', 'month']))
