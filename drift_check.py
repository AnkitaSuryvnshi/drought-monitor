import pandas as pd

d = pd.read_csv("data/composite_drought_index.csv")
t = d.groupby("year")[["ndvi", "SPI", "VCI_scaled", "CDI2"]].mean().round(3)
print("Average over all 641 districts, by year (a healthy index should hover near 0):\n")
print(t.to_string())
