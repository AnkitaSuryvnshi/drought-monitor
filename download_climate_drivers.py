import io, urllib.request
import pandas as pd

URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
txt = urllib.request.urlopen(URL, timeout=60).read().decode()
df = pd.read_csv(io.StringIO(txt), sep=r"\s+")

centre = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
          "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}
df["month"] = df["SEAS"].map(centre)
df["year"] = df["YR"]
out = df.rename(columns={"ANOM": "ONI"})[["year", "month", "ONI"]]
out["enso_phase"] = pd.cut(out["ONI"], [-9, -0.5, 0.5, 9], labels=["La Nina", "Neutral", "El Nino"])
out.to_csv("data/enso_monthly.csv", index=False)
print(out.tail(8).to_string(index=False))
print(f"\nSaved data/enso_monthly.csv ({len(out)} months, {out.year.min()}-{out.year.max()})")