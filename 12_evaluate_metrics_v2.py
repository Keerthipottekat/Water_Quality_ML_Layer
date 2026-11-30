"""
12_evaluate_metrics_v2.py -- Step 7: Held-out Test Evaluation for All 9 Models
===============================================================================
Evaluates the nine existing saved model checkpoints in models/ on their
respective held-out test datasets without retraining, tuning, or modifying any
checkpoints, splits, or existing artifacts.

Tabular models (1-6) are evaluated on:
  - data/X_test.parquet  (11,022 pre-scaled rows, 6 features)
  - data/y_test.parquet  (Status_enc: 0..4)

Sequence models (7-9) are evaluated on:
  - data/seq/X_test_seq.npy   (10,895 x 10 x 5 pre-scaled windows)
  - data/seq/X_test_site.npy  (10,895 static site encodings)
  - data/seq/y_test_seq.npy   (Status_enc: 0..4)

Outputs:
  - results/metrics_v2.csv
  - results/confusion_matrices/<model_slug>.csv

Usage:
  .\\.venv_eval\\Scripts\\python.exe 12_evaluate_metrics_v2.py
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import csv
import json
import sys
import warnings
from pathlib import Path

# Import native ML libraries before pandas/pyarrow on Windows.
import tensorflow as tf  # noqa: F401
from tensorflow import keras
import xgboost  # noqa: F401
import lightgbm  # noqa: F401
import joblib
import numpy as np
import pandas as pd

from attention_layer import get_bahdanau_attention_class
from ordinal_classifier import CumulativeLinkOrdinalClassifier  # noqa: F401
from wq_common import ROOT, STATUS_ORDER, evaluate

warnings.filterwarnings("ignore")

DATA_DIR = ROOT / "data"
SEQ_DIR = DATA_DIR / "seq"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
CM_DIR = RESULTS_DIR / "confusion_matrices"

CLASS_SLUGS = [c.lower().replace(" ", "_") for c in STATUS_ORDER]

MODEL_SPECS = [
    ("random_forest", "Random Forest", "tabular", "random_forest.pkl", "joblib"),
    ("xgboost", "XGBoost", "tabular", "xgboost_model.pkl", "joblib"),
    ("lightgbm", "LightGBM", "tabular", "lgbm_model.pkl", "joblib"),
    ("ordinal_logistic_regression", "Ordinal Logistic Regression", "tabular", "ordinal_lr.pkl", "joblib"),
    ("rbf_svm", "RBF SVM", "tabular", "rbf_svm.pkl", "joblib"),
    ("keras_mlp", "Keras MLP", "tabular", "keras_mlp.keras", "keras_tabular"),
    ("plain_lstm", "Plain LSTM", "sequence", "lstm_seq.keras", "keras_seq"),
    ("bi_gru_attention", "Bi-GRU + Attention", "sequence", "bigru_attn_infer.keras", "keras_seq_attn"),
    ("bi_lstm_attention", "Bi-LSTM + Attention", "sequence", "lstm_attn_infer.keras", "keras_seq_attn"),
]


def verify_label_ordering():
    """Confirm label encoding matches STATUS_ORDER (0..4)."""
    enc_path = ROOT / "artifacts" / "label_encodings.json"
    enc = json.loads(enc_path.read_text(encoding="utf-8"))
    expected = [enc["status_inverse"][str(i)] for i in range(len(STATUS_ORDER))]
    if expected != STATUS_ORDER:
        raise ValueError(f"Label ordering mismatch: expected {expected}, got {STATUS_ORDER}")


def load_test_datasets():
    """Load pre-scaled tabular and sequence held-out test splits."""
    X_tab = pd.read_parquet(DATA_DIR / "X_test.parquet").values.astype(float)
    y_tab = pd.read_parquet(DATA_DIR / "y_test.parquet")["Status_enc"].values.astype(int)

    X_seq = np.load(SEQ_DIR / "X_test_seq.npy")
    S_seq = np.load(SEQ_DIR / "X_test_site.npy").reshape(-1, 1).astype(np.float32)
    y_seq = np.load(SEQ_DIR / "y_test_seq.npy").astype(int)
    return (X_tab, y_tab), (X_seq, S_seq, y_seq)


def predict_from_checkpoint(checkpoint_path: Path, loader_kind: str, X_tab, X_seq, S_seq, attn_cls):
    """Load an existing saved checkpoint and return integer class predictions."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    if loader_kind == "joblib":
        model = joblib.load(checkpoint_path)
        return np.asarray(model.predict(X_tab), dtype=int)

    if loader_kind == "keras_tabular":
        model = keras.models.load_model(checkpoint_path, compile=False)
        probs = model.predict(X_tab, verbose=0, batch_size=4096)
        return np.argmax(probs, axis=1).astype(int)

    if loader_kind in ("keras_seq", "keras_seq_attn"):
        custom_objects = {"BahdanauAttention": attn_cls} if loader_kind == "keras_seq_attn" else None
        model = keras.models.load_model(checkpoint_path, custom_objects=custom_objects, compile=False)
        raw = model.predict([X_seq, S_seq], verbose=0, batch_size=2048)
        probs = raw[0] if isinstance(raw, (list, tuple)) else raw
        return np.argmax(probs, axis=1).astype(int)

    raise ValueError(f"Unknown loader_kind: {loader_kind}")


def write_confusion_matrix_csv(path: Path, cm):
    """Write a 5x5 confusion matrix CSV with explicit true/predicted class labels."""
    header = ["true_class"] + [f"pred_{c.replace(' ', '_')}" for c in STATUS_ORDER]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for cls_name, row in zip(STATUS_ORDER, cm):
            writer.writerow([cls_name] + [int(v) for v in row])


def build_metrics_row(slug, display_name, model_type, checkpoint_rel, cm_rel, res):
    """Flatten evaluation metrics and 5x5 confusion matrix into one unambiguous CSV row."""
    row = {
        "model": display_name,
        "model_type": model_type,
        "checkpoint_file": checkpoint_rel,
        "n_test_samples": res["n"],
        "accuracy": res["accuracy"],
        "macro_f1": res["macro_f1"],
        "weighted_f1": res["weighted_f1"],
        "ordinal_mae": res["ordinal_mae"],
    }
    for cls_name, cls_slug in zip(STATUS_ORDER, CLASS_SLUGS):
        row[f"f1_{cls_slug}"] = res["per_class_f1"][cls_name]
    cm = res["confusion_matrix"]
    for i, true_slug in enumerate(CLASS_SLUGS):
        for j, pred_slug in enumerate(CLASS_SLUGS):
            row[f"cm_true_{true_slug}_pred_{pred_slug}"] = int(cm[i][j])
    row["confusion_matrix_file"] = cm_rel
    return row


def main():
    verify_label_ordering()
    (X_tab, y_tab), (X_seq, S_seq, y_seq) = load_test_datasets()
    attn_cls = get_bahdanau_attention_class()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    failures = []
    for slug, display_name, model_type, fname, loader_kind in MODEL_SPECS:
        ckpt_path = MODELS_DIR / fname
        y_true = y_tab if model_type == "tabular" else y_seq
        try:
            y_pred = predict_from_checkpoint(ckpt_path, loader_kind, X_tab, X_seq, S_seq, attn_cls)
            if len(y_pred) != len(y_true):
                raise ValueError(f"Prediction length {len(y_pred)} != y_true length {len(y_true)}")
            res = evaluate(y_true, y_pred)
            cm_path = CM_DIR / f"{slug}.csv"
            write_confusion_matrix_csv(cm_path, res["confusion_matrix"])
            row = build_metrics_row(
                slug=slug,
                display_name=display_name,
                model_type=model_type,
                checkpoint_rel=f"models/{fname}",
                cm_rel=f"results/confusion_matrices/{slug}.csv",
                res=res,
            )
            rows.append(row)
            print(f"  OK {display_name:28s} n={res['n']:6d}  macro_f1={res['macro_f1']:.4f}")
        except Exception as exc:
            failures.append((display_name, str(exc)))
            print(f"  FAIL {display_name:26s} {exc}", file=sys.stderr)

    if rows:
        metrics_path = RESULTS_DIR / "metrics_v2.csv"
        pd.DataFrame(rows).to_csv(metrics_path, index=False)
        print(f"\nSaved {len(rows)}/{len(MODEL_SPECS)} models to {metrics_path}")

    if failures:
        print("\nFailed models:", file=sys.stderr)
        for name, err in failures:
            print(f"  - {name}: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
