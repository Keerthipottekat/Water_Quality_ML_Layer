"""
02_preprocess_split.py -- Water Quality ML Pipeline (river_water_quality)
=================================================================
Rebuilt (the original was missing). Turns data/combined_clean.parquet into
train / val / test splits that every later script uses.

Why the split changed
---------------------
The old split was "last 15% of each site's timeline = test", plus 100 Very Poor
rows cut from the middle of August and moved into test. Because of how the
seasons fell, that left exactly ONE Excellent reading in training (all the
Excellent water was measured on 29-31 Dec 2019), and the borrowed August rows
were near-copies of training rows, which inflated every test score.

New rule -- blocked by day, stratified:
  * a "block" is one site's readings for one calendar day; a block is never
    split, so neighbouring minute-by-minute readings never sit in train AND test
  * blocks are dealt into 7 folds with StratifiedGroupKFold:
      fold 0 -> test, fold 1 -> val, folds 2-6 -> train   (~76 / 13 / 11 %)
  * the shuffle seed is the first one (searching from 0) that gives every class
    at least MIN_ROWS rows in every split, with train holding the most
  * a 60-minute embargo drops readings that sit right next to a reading of a
    different split at the same site (priority test > val > train)
  * the scaler is fitted on TRAIN rows only

Outputs (data/ or data_no_site/, artifacts/ or artifacts_no_site/):
  X_{train,val,test}.parquet   scaled features
  y_{train,val,test}.parquet   Status_enc + WQI (the continuous index)
  dates_{split}.parquet        Date, Site (row-aligned)
  sites_test.parquet
  artifacts/scaler.pkl, label_encodings.json, split_info.json

Usage:
  python 02_preprocess_split.py              (with Site feature)
  python 02_preprocess_split.py --no-site    (deployment variant)
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from wq_common import (ROOT, SENSORS, SITE_ENCODING, STATUS_ORDER, WQI_CUTS,
                       dirs, site_flag, wqi_to_class)

N_FOLDS = 7
MIN_ROWS = 100           # every class needs at least this many rows per split
EMBARGO_MIN = 60

NO_SITE = site_flag()
D = dirs(NO_SITE)
FEATURES = SENSORS if NO_SITE else SENSORS + ["Site_enc"]


def main():
    print(f"\n### 02_preprocess_split.py  ({'no-site' if NO_SITE else 'with-site'})")
    df = pd.read_parquet(ROOT / "data" / "combined_clean.parquet")
    df = df.sort_values(["Site", "Date"]).reset_index(drop=True)
    print(f"  rows: {len(df):,}   {df.Date.min()} -> {df.Date.max()}")

    # -- label sanity: Status must be exactly the WQI band ---------------------
    enc = {s: i for i, s in enumerate(STATUS_ORDER)}
    y = df.Status.map(enc).values
    bad = int((wqi_to_class(df.WQI) != y).sum())
    print(f"  Status == WQI band (cuts {WQI_CUTS}) for all but {bad} rows")
    assert bad == 0, "labels no longer follow the WQI bands -- check the data"
    df["Site_enc"] = df.Site.map(SITE_ENCODING)

    # -- blocked, stratified split ----------------------------------------------
    groups = (df.Site + "_" + df.Date.dt.strftime("%Y-%m-%d")).values
    for seed in range(1000):
        folds = np.zeros(len(df), int)
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for k, (_, te) in enumerate(cv.split(df, y, groups)):
            folds[te] = k
        split = np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))
        cnt = pd.crosstab(split, y).reindex(["train", "val", "test"]).fillna(0).values
        if (cnt >= MIN_ROWS).all() and (cnt[0] >= cnt[1:].max(0)).all():
            break
    else:
        raise RuntimeError("no seed gave every class in every split")
    print(f"  split seed: {seed}  ({len(np.unique(groups))} site-day blocks)")

    # -- embargo ---------------------------------------------------------------
    rank = pd.Series(split).map({"train": 0, "val": 1, "test": 2}).values
    keep = np.ones(len(df), bool)
    t = df.Date.values.astype("datetime64[s]").astype(np.int64)
    for site in df.Site.unique():
        rows = np.where(df.Site.values == site)[0]
        ts, rk = t[rows], rank[rows]
        for higher in (1, 2):
            hi_t = ts[rk == higher]
            if len(hi_t) == 0:
                continue
            pos = np.searchsorted(hi_t, ts)
            near = np.minimum(np.abs(ts - hi_t[np.clip(pos, 0, len(hi_t) - 1)]),
                              np.abs(ts - hi_t[np.clip(pos - 1, 0, len(hi_t) - 1)]))
            keep[rows[(rk < higher) & (near <= EMBARGO_MIN * 60)]] = False
    print(f"  embargo dropped {int((~keep).sum())} rows next to a split boundary")
    df, split, y = df[keep].reset_index(drop=True), split[keep], y[keep]

    # -- scale (train only) and save ------------------------------------------
    scaler = StandardScaler().fit(df.loc[split == "train", FEATURES].values)
    summary = {}
    for s in ["train", "val", "test"]:
        m = split == s
        part = df[m]
        X = pd.DataFrame(scaler.transform(part[FEATURES].values), columns=FEATURES)
        X.to_parquet(D["data"] / f"X_{s}.parquet", index=False)
        pd.DataFrame({"Status_enc": y[m], "WQI": part.WQI.values}).to_parquet(
            D["data"] / f"y_{s}.parquet", index=False)
        part[["Date", "Site"]].reset_index(drop=True).to_parquet(D["data"] / f"dates_{s}.parquet", index=False)
        counts = {STATUS_ORDER[c]: int((y[m] == c).sum()) for c in range(5)}
        summary[s] = {"rows": int(m.sum()), "days": int(len(set(groups[keep][m]))), "classes": counts}
        print(f"  {s:5s} rows={m.sum():6,}  {counts}")
    df[split == "test"][["Site"]].reset_index(drop=True).to_parquet(D["data"] / "sites_test.parquet", index=False)

    joblib.dump(scaler, D["artifacts"] / "scaler.pkl")
    (D["artifacts"] / "label_encodings.json").write_text(json.dumps({
        "feature_order": FEATURES,
        "status": enc,
        "status_inverse": {str(i): s for i, s in enumerate(STATUS_ORDER)},
        "site": SITE_ENCODING,
        "wqi_cuts": WQI_CUTS,
        # lowest and highest value of each sensor in the data; the live tools
        # refuse to classify a reading outside these
        "training_range": {f: [float(df[f].min()), float(df[f].max())] for f in FEATURES if f != "Site_enc"},
    }, indent=2))
    (D["artifacts"] / "split_info.json").write_text(json.dumps({
        "method": "StratifiedGroupKFold over site-day blocks, fold0=test fold1=val rest=train",
        "seed": seed, "n_folds": N_FOLDS, "embargo_minutes": EMBARGO_MIN,
        "features": FEATURES, "splits": summary,
    }, indent=2))
    print(f"  Saved splits -> {D['data']}   scaler/encodings -> {D['artifacts']}")


if __name__ == "__main__":
    main()
