import pandas as pd
import numpy as np
from district_keys import add_district_id, map_groundwater_to_master

spi_df = add_district_id(pd.read_csv("data/rainfall_with_spi.csv"))
vci_df = add_district_id(pd.read_csv("data/ndvi_with_vci.csv"))
gwsi_df = pd.read_csv("data/groundwater_with_gwsi.csv")

print("SPI shape:", spi_df.shape)
print("VCI shape:", vci_df.shape)
print("GWSI shape:", gwsi_df.shape)

# FIX 1: merge on district_id (state+district). validate= makes pandas raise an error
# instead of silently multiplying rows if anything is still duplicated.
merged = pd.merge(
    spi_df[['district_id', 'state', 'district', 'year', 'month', 'rainfall_mm', 'SPI']],
    vci_df[['district_id', 'year', 'month', 'ndvi', 'VCI']],
    on=['district_id', 'year', 'month'],
    how='inner',
    validate='one_to_one'
)
print("\nAfter merging SPI+VCI:", merged.shape, "(should equal SPI rows:", len(spi_df), ")")


# Map each month to nearest GWSI season, to bring in groundwater stress
def month_to_season(month):
    if month in [11, 12, 1]:
        return 'Post-monsoon'
    elif month in [4, 5, 6]:
        return 'Pre-monsoon'
    else:
        return 'Other'


merged['season'] = merged['month'].apply(month_to_season)

# FIX 2: match groundwater districts to the shapefile districts (state names differ
# between sources, e.g. Telangana vs Andhra Pradesh in the 2011 shapefile)
mapping = map_groundwater_to_master(gwsi_df, spi_df[['state', 'district']])
mapping.to_csv("data/gw_district_mapping.csv", index=False)
print("\nGroundwater district matching:")
print(mapping['match_type'].value_counts().to_string())
print("Review data/gw_district_mapping.csv (check 'fuzzy' and 'unmatched' rows)")

gw = gwsi_df.merge(mapping[['state', 'district', 'district_id']], on=['state', 'district'], how='left')
gw = gw.dropna(subset=['district_id'])
# two groundwater districts can map to one shapefile district (district splits) -> average
gw_agg = gw.groupby(['district_id', 'year', 'season'], as_index=False)['GWSI'].mean()

merged = pd.merge(
    merged, gw_agg,
    on=['district_id', 'year', 'season'],
    how='left',                 # keep SPI/VCI rows even where groundwater is missing
    validate='many_to_one'
)
assert len(merged) == len(spi_df), "Row count changed after merge - duplicates still present"

print("After merging GWSI:", merged.shape)
print("Districts with at least one GWSI value:",
      merged.groupby('district_id')['GWSI'].apply(lambda s: s.notna().any()).sum(),
      "of", merged['district_id'].nunique())
print("\nGWSI coverage by year (% of rows):")
print(merged.groupby('year')['GWSI'].apply(lambda s: round(s.notna().mean() * 100, 1)).to_string())

# Normalize VCI to a SPI-like scale: (VCI - 50) / 25 maps 0-100 to -2..+2
merged['VCI_scaled'] = (merged['VCI'] - 50) / 25

# CDI: average of available standardized indexes (as before). NOTE: how many indexes
# are available changes by district and year, so n_components is recorded.
comp = ['SPI', 'VCI_scaled', 'GWSI']
merged['n_components'] = merged[comp].notna().sum(axis=1)
merged['CDI'] = merged[comp].mean(axis=1, skipna=True)

# CDI2: SPI + VCI only. Available for EVERY district and month, so its definition never
# changes over time. Used as the machine-learning target (GWSI stays an input feature).
merged['CDI2'] = merged[['SPI', 'VCI_scaled']].mean(axis=1, skipna=True)

print("\nCDI value range:", merged['CDI'].min(), "to", merged['CDI'].max())
print("Rows by number of components:\n", merged['n_components'].value_counts().sort_index().to_string())
print("\nComposite Drought classification (same convention as SPI):")
print("  CDI <= -2.0        : Extreme drought")
print("  -1.99 to -1.5      : Severe drought")
print("  -1.49 to -1.0      : Moderate drought")
print("  -0.99 to 0.99      : Near normal")
print("  1.0 and above      : Wet/healthy conditions")

merged.to_csv("data/composite_drought_index.csv", index=False)
print("\nSaved to data/composite_drought_index.csv")

sid = merged['district_id'].iloc[0]
print(f"\nSample CDI trend for {sid}:")
print(merged[merged['district_id'] == sid][
    ['year', 'month', 'SPI', 'VCI_scaled', 'GWSI', 'CDI', 'CDI2']
].sort_values(['year', 'month']))
