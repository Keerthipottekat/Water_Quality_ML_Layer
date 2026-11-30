"""
wq_common.py -- shared constants and helpers for the river_water_quality pipeline
=========================================================================
Every script imports the split rules, window builder and scoring from here,
so all models are trained on the same rows and scored the same way.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent

STATUS_ORDER = ["Excellent", "Good", "Fair", "Poor", "Very Poor"]
N_CLASSES = 5
SENSORS = ["DO", "pH", "ORP", "Cond", "Temp"]
SITE_ENCODING = {"Ganga": 0, "Sangam": 1}
SITE_NAMES = ["Ganga", "Sangam"]
RANDOM_STATE = 42

# Status is a banding of the WQI column (checked against every row in 02):
#   WQI < 10 Excellent | 10-20 Good | 20-30 Fair | 30-40 Poor | >= 40 Very Poor
# The 10 boundary is inferred: Excellent tops out at 7.45 and Good starts at
# 10.81 in the data, and the other bands are all 10 wide.
WQI_CUTS = [10.0, 20.0, 30.0, 40.0]

# Readings arrive every ~61 s. A jump bigger than this starts a new run, and
# no sequence window may span it.
MAX_GAP_SECONDS = 300


def wqi_to_class(wqi):
    return np.searchsorted(WQI_CUTS, np.asarray(wqi, dtype=float), side="right")


def site_flag(argv=None):
    """True when the script was started with --no-site."""
    return "--no-site" in (argv if argv is not None else sys.argv[1:])


def dirs(no_site: bool):
    """Data / artifact / model / report folders for the chosen feature variant."""
    sfx = "_no_site" if no_site else ""
    d = {k: ROOT / f"{k}{sfx}" for k in ("data", "artifacts", "models", "reports")}
    for p in d.values():
        p.mkdir(exist_ok=True)
    return d


# -----------------------------------------------------------------------------
# Scoring -- one definition for every model
# -----------------------------------------------------------------------------
def evaluate(y_true, y_pred, sites=None, extra=None):
    """Macro F1 is averaged over the classes present in y_true, so a class that
    does not occur in the evaluated rows can neither help nor hurt a model."""
    from sklearn.metrics import f1_score, confusion_matrix

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    present = sorted(np.unique(y_true).tolist())
    pc = f1_score(y_true, y_pred, labels=list(range(N_CLASSES)), average=None, zero_division=0)
    out = {
        "n": int(len(y_true)),
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "ordinal_mae": round(float(np.abs(y_true - y_pred).mean()), 4),
        "per_class_f1": {STATUS_ORDER[i]: (round(float(pc[i]), 4) if i in present else None)
                         for i in range(N_CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES))).tolist(),
    }
    if sites is not None:
        sites = np.asarray(sites)
        out["per_site"] = {s: evaluate(y_true[sites == s], y_pred[sites == s])
                           for s in SITE_NAMES if (sites == s).any()}
    if extra:
        out.update(extra)
    return out


def save_results(path: Path, results: list):
    path.write_text(json.dumps(results, indent=2))
    print(f"  Saved -> {path}")


def save_test_predictions(artifacts_dir: Path, model_name: str, row_idx, preds, n_rows: int):
    """Store a model's prediction for each TEST row (-1 = row not scored, e.g. a
    reading too early in its run to end a sequence window). 11_benchmark.py uses
    these to score every model on exactly the same readings."""
    out = np.full(n_rows, -1, dtype=np.int8)
    out[np.asarray(row_idx)] = np.asarray(preds)
    d = artifacts_dir / "test_predictions"
    d.mkdir(exist_ok=True)
    np.save(d / (model_name.replace(" ", "_").replace("/", "-") + ".npy"), out)


# -----------------------------------------------------------------------------
# Sequence windows -- never cross a site, a split, or a gap in the readings
# -----------------------------------------------------------------------------
def build_windows(X, y, dates, sites, window_len, extra_steps=None):
    """
    X      : (n, f) per-reading features, rows of one split, sorted by site then time
    y      : (n,)   label of each reading
    dates  : (n,)   timestamps
    sites  : (n,)   site names
    extra_steps : optional (n, g) features appended per timestep (e.g. time of day)

    Returns X_seq (N, W, f[+g]), site_enc (N,), y (N,), site_name (N,), end_idx (N,)
    The label of a window is the label of its last reading (many-to-one).
    """
    import pandas as pd

    feats = X if extra_steps is None else np.concatenate([X, extra_steps], axis=1)
    feats = feats.astype(np.float32)
    dates = pd.to_datetime(pd.Series(dates)).values
    sites = np.asarray(sites)
    idx_all = []
    for site in SITE_NAMES:
        rows = np.where(sites == site)[0]
        if len(rows) == 0:
            continue
        gap = np.diff(dates[rows]).astype("timedelta64[s]").astype(float)
        breaks = np.where((gap > MAX_GAP_SECONDS) | (gap < 0))[0] + 1
        for run in np.split(rows, breaks):
            if len(run) >= window_len:
                idx_all.append(np.lib.stride_tricks.sliding_window_view(run, window_len))
    win = np.concatenate(idx_all)                      # (N, W) row indices
    end = win[:, -1]
    return (feats[win], np.array([SITE_ENCODING[s] for s in sites[end]], dtype=np.int32),
            np.asarray(y)[end].astype(np.int32), sites[end], end)


def class_weights(y):
    from sklearn.utils.class_weight import compute_class_weight
    present = np.unique(y)
    w = compute_class_weight("balanced", classes=present, y=y)
    cw = {c: 1.0 for c in range(N_CLASSES)}
    cw.update({int(c): float(v) for c, v in zip(present, w)})
    return cw
