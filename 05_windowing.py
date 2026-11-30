"""
05_windowing.py -- Water Quality ML Pipeline (river_water_quality)
==========================================================
Build 10-step sliding windows for the LSTM / Bi-GRU / Bi-LSTM models.

  - built from the split parquet files written by 02_preprocess_split.py
  - per timestep: DO, pH, ORP, Cond, Temp (already scaled); Site is a separate
    static input
  - target = Status of the LAST reading in the window (many-to-one)
  - FIX: a window never spans two sites, two split blocks, or a gap of more
    than 5 minutes in the readings (the old version stitched together readings
    from different days and across the August hole)

Outputs (data/seq/):
  X_{split}_seq.npy (N, 10, 5), X_{split}_site.npy, y_{split}_seq.npy,
  sites_test_seq.npy, split_meta.json

Usage:
  python 05_windowing.py
"""
import json

import numpy as np
import pandas as pd

from wq_common import ROOT, SENSORS, STATUS_ORDER, build_windows

WINDOW_LEN = 10
DATA_DIR = ROOT / "data"
SEQ_DIR = DATA_DIR / "seq"
SEQ_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("\n### 05_windowing.py")
    meta = {"window_len": WINDOW_LEN, "seq_features": SENSORS}
    for split in ["train", "val", "test"]:
        X = pd.read_parquet(DATA_DIR / f"X_{split}.parquet")[SENSORS].values
        y = pd.read_parquet(DATA_DIR / f"y_{split}.parquet")["Status_enc"].values
        d = pd.read_parquet(DATA_DIR / f"dates_{split}.parquet")
        Xs, site, ys, site_name, _ = build_windows(X, y, d.Date.values, d.Site.values, WINDOW_LEN)
        np.save(SEQ_DIR / f"X_{split}_seq.npy", Xs)
        np.save(SEQ_DIR / f"X_{split}_site.npy", site)
        np.save(SEQ_DIR / f"y_{split}_seq.npy", ys)
        if split == "test":
            np.save(SEQ_DIR / "sites_test_seq.npy", site_name)
        meta[f"n_{split}_windows"] = int(len(ys))
        meta[f"n_{split}_rows"] = int(len(y))
        dist = {STATUS_ORDER[c]: int((ys == c).sum()) for c in range(5)}
        print(f"  {split:5s}: {len(y):6,} rows -> {len(ys):6,} windows {Xs.shape}  {dist}")
    (SEQ_DIR / "split_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  Saved -> {SEQ_DIR}")


if __name__ == "__main__":
    main()
