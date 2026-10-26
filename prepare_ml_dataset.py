import pandas as pd
import numpy as np

df = pd.read_csv("data/composite_drought_index.csv")
# sort/group by district_id so lags never mix two districts that share a name
df = df.sort_values(['district_id', 'year', 'month']).reset_index(drop=True)

# Lags assume consecutive months within a district - check that
month_idx = df['year'] * 12 + df['month']
step = month_idx.groupby(df['district_id']).diff()
print("Non-consecutive month steps (should be 0):", int((step.notna() & (step != 1)).sum()))

# Lag features per district (previous 1, 2, 3 months)
# CDI2 = mean(SPI, VCI_scaled): the target index (see calculate_composite_index.py)
for lag in [1, 2, 3]:
    df[f'CDI2_lag{lag}'] = df.groupby('district_id')['CDI2'].shift(lag)
    df[f'SPI_lag{lag}'] = df.groupby('district_id')['SPI'].shift(lag)
    df[f'VCI_lag{lag}'] = df.groupby('district_id')['VCI_scaled'].shift(lag)
    df[f'GWSI_lag{lag}'] = df.groupby('district_id')['GWSI'].shift(lag)

df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

# Target: next month's CDI2 (regression)
df['CDI2_target'] = df.groupby('district_id')['CDI2'].shift(-1)


def severity(x):
    if pd.isna(x): return np.nan
    if x <= -1.5: return 'Severe'
    elif x <= -1.0: return 'Moderate'
    elif x < 1.0: return 'Normal'
    else: return 'Wet'


df['severity_target'] = df['CDI2_target'].apply(severity)

# The LAST month of each district has no target yet: that is what we forecast.
latest = df[df['CDI2_target'].isna()].dropna(subset=['CDI2_lag3'])
latest.to_csv("data/ml_latest_features.csv", index=False)
print(f"Saved {len(latest)} rows of latest features (month {int(latest['year'].max())}-{int(latest['month'].iloc[-1]):02d}) "
      "to data/ml_latest_features.csv (used by forecast_next_month.py)")

# Only the CDI2 lags and the target are mandatory. GWSI is often missing.
ml_df = df.dropna(subset=['CDI2_lag3', 'CDI2_target']).reset_index(drop=True)

print("Final ML-ready shape:", ml_df.shape)
print("Rows per year:\n", ml_df['year'].value_counts().sort_index().to_string())
print("Rows with GWSI available: {:.1f}%".format(ml_df['GWSI'].notna().mean() * 100))
print(ml_df[['state', 'district', 'year', 'month', 'CDI2', 'CDI2_lag1', 'CDI2_target', 'severity_target']].head(10))

ml_df.to_csv("data/ml_ready_dataset.csv", index=False)
print("\nSaved to data/ml_ready_dataset.csv")
