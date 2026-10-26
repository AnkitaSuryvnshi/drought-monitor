import numpy as np
import pandas as pd
from district_keys import add_district_id

rain = add_district_id(pd.read_csv("data/rainfall_district_clean_ALLINDIA.csv"))
rain = rain.drop_duplicates(["district_id", "year", "month"])
m = rain[rain["month"].between(6, 9)].groupby(["district_id", "state", "year"], as_index=False).agg(
    jjas=("rainfall_mm", "sum"), n=("month", "size"))
m = m[m["n"] == 4]
m["z"] = m.groupby("district_id")["jjas"].transform(lambda s: (s - s.mean()) / s.std())

enso = pd.read_csv("data/enso_monthly.csv")
o = lambda mo: enso[enso["month"] == mo].set_index("year")["ONI"]
yr = pd.DataFrame({"ONI_DJF": o(1), "ONI_MAM": o(4), "ONI_JJA": o(7)})
nat = m.groupby("year")["z"].mean().rename("india_monsoon_z").to_frame().join(yr).dropna()

print("YEAR  ONI(DJF)  ONI(MAM)  ONI(JJA)  India monsoon anomaly (z, + = wetter)")
for y, r in nat.iterrows():
    tag = "  <- El Nino" if r.ONI_JJA >= 0.5 else ("  <- La Nina" if r.ONI_JJA <= -0.5 else "")
    print(f"{y}   {r.ONI_DJF:+.2f}     {r.ONI_MAM:+.2f}     {r.ONI_JJA:+.2f}      {r.india_monsoon_z:+.2f}{tag}")

n = len(nat)
print(f"\nYears: {n}.  A correlation beyond about +/-{2 / np.sqrt(n):.2f} is statistically meaningful.")
for c, note in [("ONI_DJF", "known in Feb"), ("ONI_MAM", "known by 1 June  <- usable for a forecast"),
                ("ONI_JJA", "only known DURING the monsoon (not a forecast)")]:
    print(f"  India monsoon vs {c}  ({note}): r = {nat[c].corr(nat['india_monsoon_z']):+.2f}")

x, y = nat["ONI_MAM"].to_numpy(), nat["india_monsoon_z"].to_numpy()
pred = np.array([np.polyval(np.polyfit(np.delete(x, i), np.delete(y, i), 1), x[i]) for i in range(n)])
print(f"\nLeave-one-year-out forecast of the India monsoon anomaly from MAM ENSO:  R2 = {1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum():+.2f}"
      "  (>0 means better than always guessing average)")

mm = m.merge(yr[["ONI_MAM"]], left_on="year", right_index=True)
cor = mm.groupby(["district_id", "state"]).apply(lambda g: g["z"].corr(g["ONI_MAM"])).rename("r_MAM").reset_index()
cor.to_csv("data/monsoon_enso_district_corr.csv", index=False)
thr = 2 / np.sqrt(n)
print(f"\nDistricts where El Nino (MAM) goes with a drier monsoon (r < -{thr:.2f}): "
      f"{(cor.r_MAM < -thr).mean() * 100:.0f}%   |   wetter (r > +{thr:.2f}): {(cor.r_MAM > thr).mean() * 100:.0f}%")
st = cor.groupby("state")["r_MAM"].agg(["mean", "count"]).sort_values("mean")
print("\nStates most linked to ENSO (mean correlation, negative = El Nino brings drier monsoon):")
print(pd.concat([st.head(6), st.tail(4)]).round(2).to_string())
print("\nSaved data/monsoon_enso_district_corr.csv")