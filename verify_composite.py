import pandas as pd

EXPECTED_DISTRICTS, EXPECTED_STATES = 641, 35

df = pd.read_csv("data/composite_drought_index.csv")

n_months = df[['year', 'month']].drop_duplicates().shape[0]
print("Total records:", len(df))
print(f"States: {df['state'].nunique()} (expected ~{EXPECTED_STATES})")
print(f"Districts (state+district): {df['district_id'].nunique()} (expected ~{EXPECTED_DISTRICTS})")
print(f"Months: {n_months} -> expected rows = {df['district_id'].nunique() * n_months}")
print("Duplicate district-months:", int(df.duplicated(['district_id', 'year', 'month']).sum()), "(must be 0)")

print("\nMissing values per column:")
print(df.isna().sum())

print("\nGWSI coverage by year (% of rows):")
print(df.groupby('year')['GWSI'].apply(lambda s: round(s.notna().mean() * 100, 1)).to_string())
no_gw = df.groupby('district_id')['GWSI'].apply(lambda s: s.notna().any())
print(f"Districts with NO groundwater data at all: {(~no_gw).sum()}")

print("\nRows by number of index components:")
print(df['n_components'].value_counts().sort_index().to_string())
print("\nCDI range:", df['CDI'].min(), "to", df['CDI'].max())
print("CDI2 range:", df['CDI2'].min(), "to", df['CDI2'].max())

print("\nSample:")
print(df.head(10))
