"""
10_train_wqi_gam.py -- Water Quality ML Pipeline (river_water_quality)
==============================================================
NEW, recommended model: WQI Spline-GAM (see wqi_regressor.py for the idea).

  1. tune the spline settings on the VALIDATION split only
     (knots x ridge strength, picked by validation macro F1)
  2. fit on train with the chosen settings, score once on test
  3. refit on ALL labelled rows (train+val+test) with the same settings for
     deployment -> wqi_gam_full.pkl. The test score above is the honest
     estimate; the full refit just gives the field model more data.

Outputs:
  models[/_no_site]/wqi_gam.pkl        (benchmarked model, trained on train)
  models[/_no_site]/wqi_gam_full.pkl   (deployment model, trained on all rows)
  artifacts[/_no_site]/evaluation_results_gam.json

Usage:
  python 10_train_wqi_gam.py
  python 10_train_wqi_gam.py --no-site
"""
import itertools
import json
import time

import joblib
import numpy as np
import pandas as pd

from wq_common import dirs, evaluate, save_results, save_test_predictions, site_flag
from wqi_regressor import WQISplineClassifier

NO_SITE = site_flag()
D = dirs(NO_SITE)
# Capped at 64 knots on purpose: more knots fit the two training rivers more
# tightly but make the curves wigglier, which is a risk on a new river.
GRID = {"n_knots": [24, 32, 48, 64], "alpha": [0.1, 1.0]}
MODEL_NAME = "WQI Spline-GAM"


def main():
    print(f"\n### 10_train_wqi_gam.py  ({'no-site' if NO_SITE else 'with-site'})")
    X = {s: pd.read_parquet(D["data"] / f"X_{s}.parquet") for s in ("train", "val", "test")}
    names = list(X["train"].columns)
    X = {s: v.values for s, v in X.items()}
    Y = {s: pd.read_parquet(D["data"] / f"y_{s}.parquet") for s in X}
    y = {s: v.Status_enc.values for s, v in Y.items()}
    w = {s: v.WQI.values for s, v in Y.items()}
    sites = {s: pd.read_parquet(D["data"] / f"dates_{s}.parquet").Site.values for s in X}

    print("  tuning on validation:")
    tried = []
    for k, a in itertools.product(GRID["n_knots"], GRID["alpha"]):
        m = WQISplineClassifier(n_knots=k, alpha=a, feature_names=names).fit(X["train"], w["train"])
        r = evaluate(y["val"], m.predict(X["val"]))
        rmse = float(np.sqrt(np.mean((m.predict_wqi(X["val"]) - w["val"]) ** 2)))
        tried.append({"n_knots": k, "alpha": a, "val_macro_f1": r["macro_f1"], "val_wqi_rmse": round(rmse, 3)})
        print(f"    knots={k:3d} alpha={a:<4}  val macro F1 {r['macro_f1']:.4f}  WQI RMSE {rmse:.3f}")
    best = max(tried, key=lambda t: (t["val_macro_f1"], -t["n_knots"]))
    print(f"  chosen: knots={best['n_knots']} alpha={best['alpha']}")

    t0 = time.time()
    model = WQISplineClassifier(n_knots=best["n_knots"], alpha=best["alpha"], feature_names=names)
    model.fit(X["train"], w["train"], X["val"], w["val"])
    secs = round(time.time() - t0, 1)
    joblib.dump(model, D["models"] / "wqi_gam.pkl")

    q = model.predict_wqi(X["test"])
    pred = model.predict(X["test"])
    save_test_predictions(D["artifacts"], MODEL_NAME, np.arange(len(pred)), pred, len(pred))
    res = evaluate(y["test"], pred, sites["test"], extra={
        "model": MODEL_NAME, "model_type": "tabular (new)", "train_time_sec": secs,
        "wqi_rmse": round(float(np.sqrt(np.mean((q - w["test"]) ** 2))), 3),
        "hyperparameters": best, "tuning": tried, "sigma": round(model.sigma_, 3)})
    res["val"] = evaluate(y["val"], model.predict(X["val"]))
    print(f"  TEST macro F1 {res['macro_f1']:.4f}  acc {res['accuracy']:.4f}  "
          f"ordinal MAE {res['ordinal_mae']:.4f}  WQI RMSE {res['wqi_rmse']}")
    print(f"  per-class F1: {res['per_class_f1']}")
    save_results(D["artifacts"] / "evaluation_results_gam.json", [res])

    # deployment refit on every labelled row (sigma kept from the validation estimate)
    full = WQISplineClassifier(n_knots=best["n_knots"], alpha=best["alpha"], feature_names=names)
    Xa = np.vstack([X[s] for s in ("train", "val", "test")])
    wa = np.concatenate([w[s] for s in ("train", "val", "test")])
    full.fit(Xa, wa)
    full.sigma_ = model.sigma_
    joblib.dump(full, D["models"] / "wqi_gam_full.pkl")
    print(f"  saved {D['models'] / 'wqi_gam.pkl'} and wqi_gam_full.pkl")


if __name__ == "__main__":
    main()
