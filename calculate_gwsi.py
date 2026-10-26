import pandas as pd
import numpy as np

df = pd.read_csv("data/groundwater_district_clean.csv")

print("Loaded shape:", df.shape)
print(df.head())


def calculate_gwsi_for_group(group):
    """For a given state + district + season, compute standardized anomaly
    of groundwater depth relative to that district-season's historical mean/std."""
    group = group.copy()
    mean_level = group['water_level_mbgl'].mean()
    std_level = group['water_level_mbgl'].std()

    if std_level == 0 or np.isnan(std_level) or len(group) < 3:
        group['GWSI'] = np.nan
        return group

    # Higher water_level_mbgl = deeper water table = worse, so flip the sign:
    # negative GWSI = groundwater stress (same convention as SPI)
    group['GWSI'] = -1 * (group['water_level_mbgl'] - mean_level) / std_level
    return group


# FIX: include state in the grouping (same district name can exist in two states)
results = []
for (state, district, season), group in df.groupby(['state', 'district', 'season']):
    results.append(calculate_gwsi_for_group(group))

df_gwsi = pd.concat(results, ignore_index=True)

print("\nColumns:", df_gwsi.columns.tolist())
print(df_gwsi.head(20))
print("\nGWSI value range:", df_gwsi['GWSI'].min(), "to", df_gwsi['GWSI'].max())
print("Year range:", df_gwsi['year'].min(), "-", df_gwsi['year'].max())
print("\nGroundwater stress classification (GWSI ranges, same convention as SPI):")
print("  GWSI <= -2.0       : Extreme groundwater stress")
print("  -1.99 to -1.5      : Severe stress")
print("  -1.49 to -1.0      : Moderate stress")
print("  -0.99 to 0.99      : Near normal")
print("  1.0 and above      : Healthy/recovering groundwater")

df_gwsi.to_csv("data/groundwater_with_gwsi.csv", index=False)
print("\nSaved to data/groundwater_with_gwsi.csv")

s0 = df_gwsi.iloc[0]
print(f"\nSample GWSI trend for {s0['district']} ({s0['state']}):")
print(df_gwsi[(df_gwsi['district'] == s0['district']) & (df_gwsi['state'] == s0['state'])]
      [['year', 'season', 'water_level_mbgl', 'GWSI']].sort_values(['year', 'season']))
