"""Shared helpers so rainfall, NDVI and groundwater line up on the SAME district.

Why this exists: some district names (Aurangabad, Raigarh, Bilaspur ...) exist in more
than one state. Grouping or joining on the district name alone mixes them together.
Rule used everywhere now:  district_id = normalised state + "|" + normalised district
"""
import difflib
import numpy as np
import pandas as pd

# Everything is mapped to the convention of the 2011 shapefile (rainfall & NDVI come
# from it). Groundwater data uses newer state names, so those get translated.
STATE_ALIASES = {
    "telangana": "andhra pradesh",       # shapefile predates the 2014 split
    "ladakh": "jammu and kashmir",
    "orissa": "odisha",
    "uttaranchal": "uttarakhand",
    "pondicherry": "puducherry",
    "nct of delhi": "delhi",
    "andaman and nicobar island": "andaman and nicobar islands",
}


def norm_text(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.lower()
            .str.replace("&", " and ", regex=False)
            .str.replace(r"[^a-z0-9 ]", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True).str.strip())


def norm_state(s: pd.Series) -> pd.Series:
    return norm_text(s).replace(STATE_ALIASES)


def add_district_id(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["district_id"] = norm_state(out["state"]) + "|" + norm_text(out["district"])
    return out


def map_groundwater_to_master(gw: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Match each groundwater (state, district) to a district_id of the shapefile list.

    Order: 1) exact state+district  2) district name that is unique in the master list
    (handles state renames / UT mergers)  3) close spelling inside the same state.
    Returns state, district, district_id, match_type  (match_type 'unmatched' = no match).
    """
    m = master[["state", "district"]].drop_duplicates().copy()
    m["sk"], m["dk"] = norm_state(m["state"]), norm_text(m["district"])
    m["district_id"] = m["sk"] + "|" + m["dk"]
    m = m.drop_duplicates(["sk", "dk"]).reset_index(drop=True)

    g = gw[["state", "district"]].drop_duplicates().copy().reset_index(drop=True)
    g["sk"], g["dk"] = norm_state(g["state"]), norm_text(g["district"])

    g = g.merge(m[["sk", "dk", "district_id"]], on=["sk", "dk"], how="left")
    g["match_type"] = np.where(g["district_id"].notna(), "exact", "")

    uniq = (m.groupby("dk").filter(lambda x: len(x) == 1)[["dk", "district_id"]]
            .rename(columns={"district_id": "id_name"}))
    g = g.merge(uniq, on="dk", how="left")
    use = g["district_id"].isna() & g["id_name"].notna()
    g.loc[use, "district_id"] = g.loc[use, "id_name"]
    g.loc[use, "match_type"] = "unique_name"
    g = g.drop(columns="id_name")

    for i in g.index[g["district_id"].isna()]:
        cands = m[m["sk"] == g.at[i, "sk"]]
        hit = difflib.get_close_matches(g.at[i, "dk"], cands["dk"].tolist(), n=1, cutoff=0.85)
        if hit:
            g.at[i, "district_id"] = cands.loc[cands["dk"] == hit[0], "district_id"].iloc[0]
            g.at[i, "match_type"] = "fuzzy"

    g.loc[g["district_id"].isna(), "match_type"] = "unmatched"
    return g[["state", "district", "district_id", "match_type"]]
