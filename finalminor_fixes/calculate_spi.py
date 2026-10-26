import pandas as pd
import numpy as np
from scipy import stats
from district_keys import add_district_id

df = add_district_id(pd.read_csv("data/rainfall_district_clean_ALLINDIA.csv"))

# safety: a state-month that was saved twice would break one-to-one merges later
before = len(df)
df = df.drop_duplicates(['district_id', 'year', 'month']).reset_index(drop=True)
print(f"Dropped {before - len(df)} duplicate rows | districts (state+district): {df['district_id'].nunique()}")


def calculate_spi_for_district_month(group):
    """For a given district + calendar month, fit a Gamma distribution
    across all years of that month's rainfall, then compute SPI per year."""
    values = group['rainfall_mm'].values

    # Handle zero-rainfall months (Gamma can't fit pure zeros well) by adding small epsilon
    values_adj = np.where(values == 0, 0.01, values)

    if len(values_adj) < 3 or np.all(values_adj == values_adj[0]):
        group = group.copy()
        group['SPI'] = np.nan
        return group

    try:
        shape, loc, scale = stats.gamma.fit(values_adj, floc=0)
        cdf = stats.gamma.cdf(values_adj, shape, loc=loc, scale=scale)
        spi = stats.norm.ppf(cdf)
        group = group.copy()
        group['SPI'] = spi
    except Exception:
        group = group.copy()
        group['SPI'] = np.nan

    return group


# FIX: group by district_id (state+district), not district name alone
results = []
for (district_id, month), group in df.groupby(['district_id', 'month']):
    results.append(calculate_spi_for_district_month(group))

df_spi = pd.concat(results, ignore_index=True)

print(df_spi.columns.tolist())
print(df_spi.head(20))
print("\nSPI value range:", df_spi['SPI'].min(), "to", df_spi['SPI'].max())
print("\nDrought severity classification (SPI ranges):")
print("  SPI >= 2.0         : Extremely wet")
print("  1.5 to 1.99        : Very wet")
print("  1.0 to 1.49        : Moderately wet")
print("  -0.99 to 0.99      : Near normal")
print("  -1.49 to -1.0      : Moderate drought")
print("  -1.99 to -1.5      : Severe drought")
print("  <= -2.0            : Extreme drought")

df_spi.to_csv("data/rainfall_with_spi.csv", index=False)
print("\nSaved to data/rainfall_with_spi.csv")

sample_id = df_spi['district_id'].iloc[0]
print(f"\nSample SPI trend for {sample_id}:")
print(df_spi[df_spi['district_id'] == sample_id][['year', 'month', 'rainfall_mm', 'SPI']].sort_values(['year', 'month']))
