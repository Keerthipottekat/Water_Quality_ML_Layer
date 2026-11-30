"""
08_build_tft_windows.py -- Water Quality ML Pipeline (river_water_quality)
==================================================================
Rebuilt (the original was missing). Builds the 30-step windows for the
Temporal Fusion Transformer. Layout matches the original data/tft files:

  per timestep (9): DO, pH, ORP, Cond, Temp (scaled),
                    hour_sin, hour_cos  (hour = hour + minute/60, period 24)
                    dow_sin,  dow_cos   (day of week, period 7)
  static:           Site_enc (0 = Ganga, 1 = Sangam)
  target:           Status of the last reading in the window

FIXES versus the original files:
  * windows never span two sites, two split blocks or a >5 min gap
  * no duplicated windows: the old train set held the single Excellent row
    copied into 500 identical windows (oversampling by duplication); class
    imbalance is now handled in the loss instead (09)

Outputs (data/tft/):
  X_{split}_tft.npy (N, 30, 9), X_{split}_site_tft.npy, y_{split}_tft.npy,
  sites_test_tft.npy, tft_split_meta.json

Usage:
  python 08_build_tft_windows.py
"""
import json

import numpy as np
import pandas as pd

from wq_common import ROOT, SENSORS, STATUS_ORDER, build_windows

WINDOW_LEN = 30
TEMPORAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
DATA_DIR = ROOT / "data"
TFT_DIR = DATA_DIR / "tft"
TFT_DIR.mkdir(parents=True, exist_ok=True)


def time_features(dates):
    t = pd.to_datetime(pd.Series(dates))
    hour = t.dt.hour + t.dt.minute / 60.0
    dow = t.dt.dayofweek
    return np.column_stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                            np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)])


def main():
    print("\n### 08_build_tft_windows.py")
    meta = {"window_len": WINDOW_LEN, "sensor_features": SENSORS, "temporal_features": TEMPORAL,
            "total_features_per_step": len(SENSORS) + len(TEMPORAL), "static_features": ["Site_enc"]}
    for split in ["train", "val", "test"]:
        X = pd.read_parquet(DATA_DIR / f"X_{split}.parquet")[SENSORS].values
        y = pd.read_parquet(DATA_DIR / f"y_{split}.parquet")["Status_enc"].values
        d = pd.read_parquet(DATA_DIR / f"dates_{split}.parquet")
        Xs, site, ys, site_name, _ = build_windows(X, y, d.Date.values, d.Site.values, WINDOW_LEN,
                                                   extra_steps=time_features(d.Date.values))
        np.save(TFT_DIR / f"X_{split}_tft.npy", Xs)
        np.save(TFT_DIR / f"X_{split}_site_tft.npy", site)
        np.save(TFT_DIR / f"y_{split}_tft.npy", ys)
        if split == "test":
            np.save(TFT_DIR / "sites_test_tft.npy", site_name)
        meta[f"n_{split}_windows"] = int(len(ys))
        meta[f"n_{split}_rows"] = int(len(y))
        dist = {STATUS_ORDER[c]: int((ys == c).sum()) for c in range(5)}
        print(f"  {split:5s}: {len(y):6,} rows -> {len(ys):6,} windows {Xs.shape}  {dist}")
    (TFT_DIR / "tft_split_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  Saved -> {TFT_DIR}")


if __name__ == "__main__":
    main()
