import pandas as pd
import numpy as np
from district_keys import add_district_id

DETREND = True   # remove each district's long-term NDVI trend (greening / sensor drift) before computing VCI

df = add_district_id(pd.read_csv("data/ndvi_district_clean_ALLINDIA.csv"))

before = len(df)
df = df.drop_duplicates(['district_id', 'year', 'month']).reset_index(drop=True)
print(f"Dropped {before - len(df)} duplicate rows | districts (state+district): {df['district_id'].nunique()}")
print("Loaded shape:", df.shape)

df['ndvi_raw'] = df['ndvi']
if DETREND:
    t = df['year'] + (df['month'] - 1) / 12
    anom = df['ndvi'] - df.groupby(['district_id', 'month'])['ndvi'].transform('mean')
    tc = t - t.groupby(df['district_id']).transform('mean')
    ac = anom - anom.groupby(df['district_id']).transform('mean')
    slope = (tc * ac).groupby(df['district_id']).transform('sum') / (tc ** 2).groupby(df['district_id']).transform('sum')
    df['ndvi'] = df['ndvi_raw'] - slope * (t - t.max())
    print(f"\nDetrended NDVI. Median trend: {slope.median() * 10:+.4f} NDVI per decade "
          f"({(slope > 0).mean() * 100:.0f}% of districts are greening).")
    print("Average NDVI by year  raw -> detrended:")
    print(df.groupby('year')[['ndvi_raw', 'ndvi']].mean().round(3).iloc[::5].to_string())


def calculate_vci_for_group(group):
    group = group.copy()
    ndvi_min = group['ndvi'].min()
    ndvi_max = group['ndvi'].max()

    if ndvi_max == ndvi_min or len(group) < 3:
        group['VCI'] = np.nan
        return group

    group['VCI'] = ((group['ndvi'] - ndvi_min) / (ndvi_max - ndvi_min)) * 100
    return group


results = []
for (district_id, month), group in df.groupby(['district_id', 'month']):
    results.append(calculate_vci_for_group(group))

df_vci = pd.concat(results, ignore_index=True)

print("\nVCI value range:", df_vci['VCI'].min(), "to", df_vci['VCI'].max())
print("Average VCI by year (should now hover around 40-60 instead of climbing):")
print(df_vci.groupby('year')['VCI'].mean().round(1).iloc[::3].to_string())

df_vci.to_csv("data/ndvi_with_vci.csv", index=False)
print("\nSaved to data/ndvi_with_vci.csv")