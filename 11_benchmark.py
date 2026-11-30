"""
11_benchmark.py -- Water Quality ML Pipeline (river_water_quality)
==========================================================
Brings every model together into one fair comparison and picks the model the
field dashboard uses.

  1. Main table -- every model scored on the SAME test readings: the test rows
     that also end a 30-step TFT window (sequence models need history, so they
     cannot score the first readings of each run). Full-test scores are kept too.
  2. New-river check -- the per-reading models are retrained without the Site
     feature on ONE site and scored on the OTHER (Ganga->Sangam, Sangam->Ganga).
     This is the closest thing in the data to the real job: a river the model
     has never seen. (Sequence models are left out: too slow to retrain twice
     and the main table already shows they do not help.) Macro F1 here only
     averages classes with >= 30 rows at the target site, because Sangam has a
     single Excellent reading and one row should not swing the score.
  3. Legacy -- the numbers claimed in the old write-up and the score the
     delivered model files actually get on their own (old) test set.
  4. Recommendation -- best no-site model by test macro F1 (ties: ordinal MAE),
     written to artifacts_no_site/recommended_model.json for the dashboard.

Outputs:
  reports/benchmark.json, reports/benchmark.md
  artifacts/recommended_model.json, artifacts_no_site/recommended_model.json

Usage (after 03, 07, 09, 10 with and without --no-site):
  python 11_benchmark.py
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import importlib.util
import json
import sys
from datetime import date

try:
    import tensorflow  # noqa: F401  (load before pandas, see 03)
    HAVE_TF = True
except ImportError:
    HAVE_TF = False
import xgboost  # noqa: F401
import lightgbm  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from wq_common import ROOT, SENSORS, STATUS_ORDER, class_weights, evaluate
from wqi_regressor import WQISplineClassifier

ART, ART_NS = ROOT / "artifacts", ROOT / "artifacts_no_site"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
GAM = "WQI Spline-GAM"
TFT = "TFT (Temporal Fusion Transformer)"
ORDER = ["Random Forest", "XGBoost", "LightGBM", "Ordinal LR (sklearn-cumulative-link)",
         "Subsampled RBF SVM", "Keras MLP", "Plain LSTM", "Adaptive Bi-GRU", "Adaptive Bi-LSTM", TFT, GAM]
SHORT = {"Ordinal LR (sklearn-cumulative-link)": "Ordinal LR", "Subsampled RBF SVM": "RBF SVM", TFT: "TFT"}
DEPLOY_FILES = {"Random Forest": "random_forest.pkl", "XGBoost": "xgboost_model.pkl", "LightGBM": "lgbm_model.pkl",
                "Ordinal LR (sklearn-cumulative-link)": "ordinal_lr.pkl", "Subsampled RBF SVM": "rbf_svm.pkl",
                GAM: "wqi_gam_full.pkl"}

# What the old write-up (generate_docx.py, Aug 2026) claimed, and what the
# delivered model files score when re-run on their own old test set with the
# 100 transplanted August rows removed (legacy/legacy_rerun_results.json).
LEGACY_CLAIMED = {"Random Forest": 0.53, "XGBoost": 0.53, "LightGBM": 0.53,
                  "Ordinal LR (sklearn-cumulative-link)": 0.49, "Subsampled RBF SVM": 0.18, "Keras MLP": 0.24,
                  "Plain LSTM": 0.15, "Adaptive Bi-GRU": 0.15, "Adaptive Bi-LSTM": 0.15, TFT: 0.56}
LEGACY_KEYS = {"Random Forest": "Random Forest", "XGBoost": "XGBoost", "LightGBM": "LightGBM",
               "Ordinal LR (sklearn-cumulative-link)": "Ordinal LR", "Subsampled RBF SVM": "RBF SVM",
               "Keras MLP": "Keras MLP", "Plain LSTM": "Plain LSTM", "Adaptive Bi-GRU": "Bi-GRU + attention",
               "Adaptive Bi-LSTM": "Bi-LSTM + attention", TFT: "TFT (PyTorch)"}


def load_json(p):
    return json.loads(p.read_text()) if p.exists() else []


def short(name):
    return SHORT.get(name, name)


def pick(r):
    return {k: r[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1", "ordinal_mae", "per_class_f1")}


# -----------------------------------------------------------------------------
# 2. new-river check
# -----------------------------------------------------------------------------
def load_trainers():
    spec = importlib.util.spec_from_file_location("train03", ROOT / "03_train_evaluate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    trainers = {name: fn for name, fn, _, _ in m.MODELS}
    if HAVE_TF:
        trainers["Keras MLP"] = m.train_keras_mlp
    return trainers


def cross_site():
    df = pd.read_parquet(ROOT / "data" / "combined_clean.parquet").sort_values(["Site", "Date"])
    y_all = df.Status.map({s: i for i, s in enumerate(STATUS_ORDER)}).values
    trainers = load_trainers()
    out = {}
    for src, dst in (("Ganga", "Sangam"), ("Sangam", "Ganga")):
        tr, te = (df.Site == src).values, (df.Site == dst).values
        groups = df.Date.dt.strftime("%Y-%m-%d").values[tr]
        _, va_idx = next(StratifiedGroupKFold(7, shuffle=True, random_state=0).split(groups, y_all[tr], groups))
        is_val = np.zeros(tr.sum(), bool)
        is_val[va_idx] = True
        sc = StandardScaler().fit(df[SENSORS].values[tr][~is_val])
        Xs, Xt = sc.transform(df[SENSORS].values[tr]), sc.transform(df[SENSORS].values[te])
        X = {"train": Xs[~is_val], "val": Xs[is_val]}
        y = {"train": y_all[tr][~is_val], "val": y_all[tr][is_val]}
        # Sangam has one single Excellent reading; early-stopping libraries
        # reject a validation class that training never saw, so drop such rows
        vk = np.isin(y["val"], np.unique(y["train"]))
        X["val"], y["val"] = X["val"][vk], y["val"][vk]
        w_val = df.WQI.values[tr][is_val][vk]
        yt = y_all[te]
        keep = [c for c in range(5) if (yt == c).sum() >= 30]
        cw = class_weights(y["train"])
        preds = {}
        for name, fn in trainers.items():
            if name == "Keras MLP":   # train_keras_mlp saves its model; keep it out of models/
                import tensorflow as tf
                from tensorflow import keras
                tf.random.set_seed(42)
                mdl = keras.Sequential([keras.Input((5,)), keras.layers.Dense(128, activation="relu"),
                                        keras.layers.Dropout(0.3), keras.layers.Dense(64, activation="relu"),
                                        keras.layers.Dropout(0.3), keras.layers.Dense(32, activation="relu"),
                                        keras.layers.Dense(5, activation="softmax")])
                mdl.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy")
                mdl.fit(X["train"], y["train"], validation_data=(X["val"], y["val"]), epochs=200, batch_size=256,
                        class_weight=cw, verbose=0, callbacks=[keras.callbacks.EarlyStopping(
                            monitor="val_loss", patience=15, restore_best_weights=True)])
                preds[name] = mdl.predict(Xt, verbose=0, batch_size=4096).argmax(1)
            else:
                preds[name] = fn(X, y, cw).predict(Xt)
        hp = json.loads((ART_NS / "evaluation_results_gam.json").read_text())[0]["hyperparameters"]
        gam = WQISplineClassifier(n_knots=hp["n_knots"], alpha=hp["alpha"]).fit(
            X["train"], df.WQI.values[tr][~is_val], X["val"], w_val)
        preds[GAM] = gam.predict(Xt)
        for name, p in preds.items():
            out.setdefault(name, {})[f"{src}->{dst}"] = {
                "accuracy": round(float((p == yt).mean()), 4),
                "macro_f1": round(float(f1_score(yt, p, labels=keep, average="macro", zero_division=0)), 4),
                "ordinal_mae": round(float(np.abs(p - yt).mean()), 4)}
        print(f"  {src} -> {dst}: done ({len(preds)} models)", flush=True)
    for name, r in out.items():
        r["mean_macro_f1"] = round(np.mean([v["macro_f1"] for v in r.values()]), 4)
        r["mean_accuracy"] = round(np.mean([v["accuracy"] for v in r.values() if isinstance(v, dict)]), 4)
    return out


# -----------------------------------------------------------------------------
def main():
    print("\n### 11_benchmark.py")
    res = {r["model"]: r for f in ("evaluation_results.json", "evaluation_results_sequence.json",
                                   "evaluation_results_tft.json", "evaluation_results_gam.json")
           for r in load_json(ART / f)}
    res_ns = {r["model"]: r for f in ("evaluation_results.json", "evaluation_results_gam.json")
              for r in load_json(ART_NS / f)}
    missing = [m for m in ORDER if m not in res]
    if missing:
        print(f"  [WARN] no results yet for: {missing}")

    # 1. common rows
    y_test = pd.read_parquet(ROOT / "data" / "y_test.parquet")["Status_enc"].values
    pred_dir = ART / "test_predictions"
    preds = {m: np.load(pred_dir / (m.replace(" ", "_").replace("/", "-") + ".npy")) for m in res
             if (pred_dir / (m.replace(" ", "_").replace("/", "-") + ".npy")).exists()}
    common = np.all(np.stack([p >= 0 for p in preds.values()]), axis=0)
    print(f"  common test rows: {common.sum():,} of {len(y_test):,}")

    print("  new-river check (train on one site, test on the other) ...")
    xs = cross_site()
    legacy = load_json(ROOT / "legacy" / "legacy_rerun_results.json") or {}

    rows = []
    for m in ORDER:
        if m not in res:
            continue
        r = res[m]
        row = {"model": m, "short": short(m), "type": r.get("model_type", "tabular"), "new": m == GAM,
               "test": pick(evaluate(y_test[common], preds[m][common])) if m in preds else None,
               "test_full": pick(r), "val_macro_f1": r.get("val", {}).get("macro_f1"),
               "train_time_sec": r.get("train_time_sec"),
               "no_site_test": pick(res_ns[m]) if m in res_ns else None,
               "cross_site": xs.get(m),
               "legacy_claimed_f1": LEGACY_CLAIMED.get(m),
               "legacy_rerun_f1": (round(legacy[LEGACY_KEYS[m]]["test_clean"]["macro_present"], 4)
                                   if m in LEGACY_KEYS and LEGACY_KEYS[m] in legacy else None)}
        rows.append(row)

    # 4. recommendation
    cands = [r for r in rows if r["no_site_test"] and r["model"] in DEPLOY_FILES]
    rec = max(cands, key=lambda r: (r["no_site_test"]["macro_f1"], -r["no_site_test"]["ordinal_mae"]))
    best_ws = max((r for r in rows if r["test"]), key=lambda r: (r["test"]["macro_f1"], -r["test"]["ordinal_mae"]))
    rec_info = {"model_name": rec["model"], "model_file": DEPLOY_FILES[rec["model"]],
                "macro_f1": rec["no_site_test"]["macro_f1"], "accuracy": rec["no_site_test"]["accuracy"],
                "ordinal_mae": rec["no_site_test"]["ordinal_mae"],
                "new_river_macro_f1": (rec["cross_site"] or {}).get("mean_macro_f1"),
                "chosen_on": "test macro F1 of the no-site models (11_benchmark.py)", "date": str(date.today())}
    (ART_NS / "recommended_model.json").write_text(json.dumps(rec_info, indent=2))
    (ART / "recommended_model.json").write_text(json.dumps({
        "model_name": best_ws["model"], "macro_f1": best_ws["test"]["macro_f1"],
        "ordinal_mae": best_ws["test"]["ordinal_mae"]}, indent=2))

    split = json.loads((ART / "split_info.json").read_text())
    bench = {"generated": str(date.today()), "common_test_rows": int(common.sum()),
             "full_test_rows": int(len(y_test)), "split": split, "recommended": rec_info, "models": rows}
    (REPORTS / "benchmark.json").write_text(json.dumps(bench, indent=2))
    write_markdown(bench)

    print(f"\n  {'model':22s} {'macroF1':>8} {'acc':>7} {'MAE':>6} {'no-site':>8} {'new-river':>9} {'claimed':>8} {'delivered':>9}")
    for r in rows:
        t = r["test"] or {}
        print(f"  {r['short']:22s} {t.get('macro_f1', float('nan')):8.4f} {t.get('accuracy', float('nan')):7.4f} "
              f"{t.get('ordinal_mae', float('nan')):6.3f} {fmt(r['no_site_test'], 'macro_f1'):>8} "
              f"{fmt(r['cross_site'], 'mean_macro_f1'):>9} {fmt(r, 'legacy_claimed_f1'):>8} {fmt(r, 'legacy_rerun_f1'):>9}")
    print(f"\n  RECOMMENDED (deployed, no-site): {rec['model']}  -> artifacts_no_site/recommended_model.json")
    print(f"  Saved reports/benchmark.json and reports/benchmark.md")


def fmt(d, k, nd=4):
    v = (d or {}).get(k)
    return "-" if v is None else f"{v:.{nd}f}"


def write_markdown(b):
    L = ["# Model benchmark -- river_water_quality", "",
         f"Generated {b['generated']} by `11_benchmark.py`.", "",
         "## How the models were tested", "",
         "* **Split:** whole days per site are kept together and dealt into train / validation / test so that "
         "every water class appears in all three (`02_preprocess_split.py`). A 60-minute buffer separates the "
         "parts. All models train on the training days only.",
         f"* **Main table:** every model is scored on the same {b['common_test_rows']:,} test readings "
         f"(of {b['full_test_rows']:,}; sequence models need 30 minutes of history, so the first readings "
         "of each run are left out for everyone).",
         "* **New river:** per-reading models retrained without Site on one site and tested on the other; "
         "mean macro F1 of the two directions.",
         "* **Macro F1** averages the F1 of the five classes equally, so rare classes count as much as common ones.",
         "", "## Results", "",
         "| Model | Type | Macro F1 | Accuracy | Ordinal MAE | No-site F1 | New-river F1 | Claimed in old write-up | Delivered files (old test) |",
         "|---|---|---|---|---|---|---|---|---|"]
    rec = b["recommended"]["model_name"]
    for r in sorted(b["models"], key=lambda r: -(r["test"] or {}).get("macro_f1", 0)):
        t = r["test"] or {}
        name = f"**{r['short']}** (new, recommended)" if r["model"] == rec else (
            f"{r['short']} (new)" if r["new"] else r["short"])
        L.append(f"| {name} | {r['type']} | {fmt(t, 'macro_f1')} | {fmt(t, 'accuracy')} | {fmt(t, 'ordinal_mae', 3)} | "
                 f"{fmt(r['no_site_test'], 'macro_f1')} | {fmt(r['cross_site'], 'mean_macro_f1')} | "
                 f"{fmt(r, 'legacy_claimed_f1', 2)} | {fmt(r, 'legacy_rerun_f1')} |")
    L += ["", "## Per-class F1 (main table)", "",
          "| Model | " + " | ".join(STATUS_ORDER) + " |", "|---|" + "---|" * 5]
    for r in b["models"]:
        pc = (r["test"] or {}).get("per_class_f1", {})
        L.append(f"| {r['short']} | " + " | ".join(fmt(pc, c) for c in STATUS_ORDER) + " |")
    L += ["", "## New-river check in detail", "", "| Model | Ganga->Sangam F1 | acc | Sangam->Ganga F1 | acc |",
          "|---|---|---|---|---|"]
    for r in b["models"]:
        c = r["cross_site"]
        if c:
            a, s = c.get("Ganga->Sangam", {}), c.get("Sangam->Ganga", {})
            L.append(f"| {r['short']} | {fmt(a, 'macro_f1')} | {fmt(a, 'accuracy')} | {fmt(s, 'macro_f1')} | {fmt(s, 'accuracy')} |")
    L += ["", "## Recommendation", "", f"Deployed model: **{rec}** "
          f"(no-site test macro F1 {b['recommended']['macro_f1']}, accuracy {b['recommended']['accuracy']}, "
          f"new-river F1 {b['recommended']['new_river_macro_f1']}). "
          "See `wqi_regressor.py` for how it works and `reports/legacy_audit.md` for what was wrong before.", "",
          "Caveat: every number here comes from two sites on two rivers in 2019-20. No model has seen the "
          "Kerala river, so field predictions are indicative until checked against lab measurements."]
    (REPORTS / "benchmark.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
