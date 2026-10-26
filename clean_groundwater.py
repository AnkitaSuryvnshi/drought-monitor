import pandas as pd

df = pd.read_csv("data/groundwater_raw_v2.csv", encoding="latin1")

# Parse date column
df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d', errors='coerce')

# Extract year and a "season" based on month (matches the pre/post-monsoon pattern loosely)
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month

def get_season(month):
    if month in [11, 1]:  # Nov/Jan post-monsoon-ish
        return 'Post-monsoon'
    elif month in [4, 5]:  # Apr/May pre-monsoon
        return 'Pre-monsoon'
    else:
        return 'Other'

df['season'] = df['month'].apply(get_season)

# Clean state/district names — standardize case and strip whitespace
df['state'] = df['state_name'].astype(str).str.strip().str.title()
df['district'] = df['district_name'].astype(str).str.strip().str.title()

# 'currentlevel' is the actual groundwater depth (meters below ground level)
df['water_level_mbgl'] = pd.to_numeric(df['currentlevel'], errors='coerce')

# Drop rows with missing essential data
df_clean = df.dropna(subset=['water_level_mbgl', 'year', 'state', 'district'])

# Aggregate: average groundwater level per district per year per season
district_gw = (df_clean.groupby(['state', 'district', 'year', 'season'])['water_level_mbgl']
               .mean()
               .reset_index())

print(district_gw.head(20))
print("\nTotal district-season-year records:", len(district_gw))
print("Unique states:", district_gw['state'].nunique())
print("Unique districts:", district_gw['district'].nunique())
print("Year range:", district_gw['year'].min(), "-", district_gw['year'].max())

# Save cleaned version
district_gw.to_csv("data/groundwater_district_clean.csv", index=False)
print("\nSaved to data/groundwater_district_clean.csv")