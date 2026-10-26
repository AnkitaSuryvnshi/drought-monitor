import pandas as pd
import numpy as np
from scipy import stats
from district_keys import add_district_id

SPI_SCALE = 3   # months of accumulated rainfall (SPI-3). Use 1, 3, 6 ... if you want to compare.

df = add_district_id(pd.read_csv("data/rainfall_district_clean_ALLINDIA.csv"))

# safety: a state-month that was saved twice would break one-to-one merges later
before = len(df)
df = df.drop_duplicates(['district_id', 'year', 'month']).reset_index(drop=True)
print(f"Dropped {before - len(df)} duplicate rows | districts (state+district): {df['district_id'].nunique()}")

# --- Accumulate rainfall over the last SPI_SCALE months, separately for each district ---
df = df.sort_values(['district_id', 'year', 'month']).reset_index(drop=True)
month_idx = df['year'] * 12 + df['month']
gap = month_idx.groupby(df['district_id']).diff()
print("Non-consecutive month steps (should be 0):", int((gap.notna() & (gap != 1)).sum()))

df['rainfall_accum'] = (df.groupby('district_id')['rainfall_mm']
                          .transform(lambda s: s.rolling(SPI_SCALE, min_periods=SPI_SCALE).sum()))


def calculate_spi_for_district_month(group):
    """For one district + calendar month: fit a Gamma distribution to the accumulated
    rainfall of all years, then convert each year to a standard-normal score (the SPI)."""
    group = group.copy()
    values = group['rainfall_accum'].values
    ok = ~np.isnan(values)
    group['SPI'] = np.nan

    if ok.sum() < 5:                      # too little history for this month
        return group

    v = values[ok]
    zero = v <= 0
    p0 = zero.mean()                      # probability of a totally dry accumulation
    pos = v[~zero]
    if len(pos) < 5 or np.all(pos == pos[0]):
        return group

    try:
        shape, loc, scale = stats.gamma.fit(pos, floc=0)
        cdf = p0 + (1 - p0) * stats.gamma.cdf(v, shape, loc=loc, scale=scale)
        cdf = np.clip(cdf, 1e-4, 1 - 1e-4)
        group.loc[ok, 'SPI'] = stats.norm.ppf(cdf)
    except Exception:
        pass
    return group


# group by district_id (state+district), not district name alone
results = []
for (district_id, month), group in df.groupby(['district_id', 'month']):
    results.append(calculate_spi_for_district_month(group))

df_spi = pd.concat(results, ignore_index=True).sort_values(['district_id', 'year', 'month']).reset_index(drop=True)

print(f"\nSPI-{SPI_SCALE} columns:", df_spi.columns.tolist())
print(df_spi.head(20))
print("\nSPI value range:", df_spi['SPI'].min(), "to", df_spi['SPI'].max())
print(f"Rows without SPI (first {SPI_SCALE - 1} months of each district + gaps): {int(df_spi['SPI'].isna().sum())}")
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
print(f"\nSample SPI-{SPI_SCALE} trend for {sample_id}:")
print(df_spi[df_spi['district_id'] == sample_id][['year', 'month', 'rainfall_mm', 'rainfall_accum', 'SPI']])