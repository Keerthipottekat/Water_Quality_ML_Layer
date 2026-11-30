"""
03_train_evaluate.py -- Water Quality ML Pipeline (river_water_quality)
===============================================================
Train the six tabular models on the split from 02_preprocess_split.py.

Models (all class-weighted):
  1. Random Forest
  2. XGBoost
  3. LightGBM
  4. Ordinal Logistic Regression (cumulative-link, ordinal_classifier.py)
  5. Subsampled RBF SVM
  6. Keras MLP

Fixes versus the previous version:
  * every model now trains on the TRAIN split only. The validation split is
    used for early stopping and nothing else, and the test split only for the
    final score. (Before, the sklearn models were refit on train+val, but the
    sequence models were not, so the comparison was not like-for-like.)
  * the MLP keeps its early-stopped weights instead of being refit blind
  * one scoring function for every model (wq_common.evaluate)

Outputs:
  models[/_no_site]/<name>.pkl / keras_mlp.keras
  artifacts[/_no_site]/evaluation_results.json   (read by 11_benchmark.py)

Usage:
  python 03_train_evaluate.py              (with Site feature)
  python 03_train_evaluate.py --no-site
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import sys
import time
import warnings

import numpy as np

# Native libraries first: on some Windows setups loading pyarrow (pandas) before
# them crashes their DLLs.
SKIP_MLP = "--skip-mlp" in sys.argv
if not SKIP_MLP:
    import tensorflow  # noqa: F401
import xgboost as xgb
import lightgbm as lgb
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from ordinal_classifier import CumulativeLinkOrdinalClassifier
from wq_common import (N_CLASSES, RANDOM_STATE, class_weights, dirs, evaluate,
                       save_results, save_test_predictions, site_flag)

warnings.filterwarnings("ignore")

NO_SITE = site_flag()
D = dirs(NO_SITE)


def banner(msg):
    print("\n" + "=" * 70 + f"\n  {msg}\n" + "=" * 70, flush=True)


def load_data():
    banner("Loading split data")
    X = {s: pd.read_parquet(D["data"] / f"X_{s}.parquet") for s in ("train", "val", "test")}
    feature_names = list(X["train"].columns)
    X = {s: v.values.astype(float) for s, v in X.items()}
    y = {s: pd.read_parquet(D["data"] / f"y_{s}.parquet")["Status_enc"].values.astype(int) for s in X}
    sites = {s: pd.read_parquet(D["data"] / f"dates_{s}.parquet")["Site"].values for s in X}
    for s in X:
        print(f"  X_{s}: {X[s].shape}")
    print(f"  features: {feature_names}")
    return X, y, sites, feature_names


# -----------------------------------------------------------------------------
# MODELS
# -----------------------------------------------------------------------------
def train_random_forest(X, y, cw):
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight=cw,
                                n_jobs=-1, random_state=RANDOM_STATE)
    return rf.fit(X["train"], y["train"])


class _RemappedClassifier:
    """XGBoost needs labels 0..k-1. When a class is absent from the training
    rows (only happens in the cross-site check of 11_benchmark.py, where one
    site has no Excellent water) train on the present classes and map back."""

    def __init__(self, model, classes):
        self.model, self.classes = model, classes

    def predict(self, X):
        return self.classes[self.model.predict(X)]


def train_xgboost(X, y, cw):
    classes = np.unique(y["train"])
    if not np.array_equal(classes, np.arange(len(classes))):
        keep = np.isin(y["val"], classes)
        Xr = {"train": X["train"], "val": X["val"][keep]}
        yr = {"train": np.searchsorted(classes, y["train"]), "val": np.searchsorted(classes, y["val"][keep])}
        return _RemappedClassifier(train_xgboost(Xr, yr, cw), classes)
    model = xgb.XGBClassifier(
        n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", objective="multi:softprob",
        eval_metric="mlogloss", early_stopping_rounds=30, n_jobs=-1,
        random_state=RANDOM_STATE, verbosity=0)
    model.fit(X["train"], y["train"], sample_weight=compute_sample_weight("balanced", y["train"]),
              eval_set=[(X["val"], y["val"])],
              sample_weight_eval_set=[compute_sample_weight("balanced", y["val"])], verbose=False)
    print(f"  best iteration (early stopping on val): {model.best_iteration}")
    return model


def train_lightgbm(X, y, cw):
    model = lgb.LGBMClassifier(
        n_estimators=1000, num_leaves=63, learning_rate=0.05, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
        n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    model.fit(X["train"], y["train"], eval_set=[(X["val"], y["val"])],
              callbacks=[lgb.early_stopping(30, verbose=False)])
    print(f"  best iteration: {model.best_iteration_}")
    return model


def train_ordinal_lr(X, y, cw):
    return CumulativeLinkOrdinalClassifier(C=1.0, max_iter=1000, class_weight=cw).fit(X["train"], y["train"])


def train_rbf_svm(X, y, cw):
    # SVC training cost grows with n^2-n^3, so it sees a 10k stratified sample
    n = min(10000, len(y["train"]))
    idx, _ = next(StratifiedShuffleSplit(1, train_size=n, random_state=RANDOM_STATE)
                  .split(X["train"], y["train"]))
    print(f"  trained on {n:,} stratified rows")
    return SVC(kernel="rbf", class_weight=cw, random_state=RANDOM_STATE).fit(X["train"][idx], y["train"][idx])


class KerasSklearnWrapper:
    def __init__(self, keras_model):
        self.model = keras_model

    def predict(self, X):
        return np.argmax(self.model.predict(X, verbose=0, batch_size=4096), axis=1)


def train_keras_mlp(X, y, cw):
    import tensorflow as tf
    from tensorflow import keras
    # Fully seeded and deterministic: without this the MLP's test macro F1
    # swung between 0.86 and 0.98 from one run to the next on identical data.
    keras.utils.set_random_seed(RANDOM_STATE)
    tf.config.experimental.enable_op_determinism()
    inp = keras.Input(shape=(X["train"].shape[1],), name="sensor_input")
    h = keras.layers.Dense(128, activation="relu")(inp)
    h = keras.layers.Dropout(0.3)(h)
    h = keras.layers.Dense(64, activation="relu")(h)
    h = keras.layers.Dropout(0.3)(h)
    h = keras.layers.Dense(32, activation="relu")(h)
    out = keras.layers.Dense(N_CLASSES, activation="softmax", name="output")(h)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    hist = model.fit(
        X["train"], y["train"], validation_data=(X["val"], y["val"]), epochs=200,
        batch_size=256, class_weight=cw, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6)])
    print(f"  stopped after {len(hist.history['loss'])} epochs "
          f"(best epoch {int(np.argmin(hist.history['val_loss'])) + 1})")
    model.save(D["models"] / "keras_mlp.keras")
    return KerasSklearnWrapper(model)


MODELS = [
    # name,                                   trainer,            file,                 has_importance
    ("Random Forest",                         train_random_forest, "random_forest.pkl", True),
    ("XGBoost",                               train_xgboost,       "xgboost_model.pkl", True),
    ("LightGBM",                              train_lightgbm,      "lgbm_model.pkl",    True),
    ("Ordinal LR (sklearn-cumulative-link)",  train_ordinal_lr,    "ordinal_lr.pkl",    False),
    ("Subsampled RBF SVM",                    train_rbf_svm,       "rbf_svm.pkl",       False),
]


def main():
    print("\n" + "#" * 70 + f"\n  03_train_evaluate.py  ({'no-site' if NO_SITE else 'with-site'})\n" + "#" * 70)
    X, y, sites, feature_names = load_data()
    cw = class_weights(y["train"])
    print(f"\n  class weights (balanced, from train): { {k: round(v, 3) for k, v in cw.items()} }")

    trainers = list(MODELS)
    if not SKIP_MLP:
        trainers.append(("Keras MLP", train_keras_mlp, None, False))

    results = []
    for name, trainer, fname, has_imp in trainers:
        banner(name)
        t0 = time.time()
        model = trainer(X, y, cw)
        secs = round(time.time() - t0, 1)
        if fname:
            joblib.dump(model, D["models"] / fname)
        pred = model.predict(X["test"])
        save_test_predictions(D["artifacts"], name, np.arange(len(pred)), pred, len(pred))
        res = evaluate(y["test"], pred, sites["test"],
                       extra={"model": name, "model_type": "tabular", "train_time_sec": secs})
        res["val"] = evaluate(y["val"], model.predict(X["val"]))
        if has_imp:
            res["feature_importances"] = {f: round(float(v), 5)
                                          for f, v in zip(feature_names, model.feature_importances_)}
        print(f"  trained in {secs}s | test macro F1 {res['macro_f1']:.4f}  acc {res['accuracy']:.4f}  "
              f"ordinal MAE {res['ordinal_mae']:.4f} | val macro F1 {res['val']['macro_f1']:.4f}")
        results.append(res)

    save_results(D["artifacts"] / "evaluation_results.json", results)
    best = max(results, key=lambda r: r["macro_f1"])
    print(f"\n  best tabular model on test: {best['model']} (macro F1 {best['macro_f1']})")
    print("  (the overall recommendation is made in 11_benchmark.py)")


if __name__ == "__main__":
    main()
