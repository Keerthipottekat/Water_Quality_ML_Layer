"""
07_evaluate_sequence_models.py -- Water Quality ML Pipeline (river_water_quality)
=========================================================================
Score the three sequence models on the test windows, check that each saved
inference file gives exactly the same answers as the trained model, and draw
attention heatmaps.

Outputs:
  artifacts/evaluation_results_sequence.json
  artifacts/test_predictions/<model>.npy
  reports/eda_plots/attn_<model>_<class>.png

Usage:
  python 07_evaluate_sequence_models.py
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import sys
import warnings

import tensorflow as tf  # noqa: F401  (load before pandas, see 03)
from tensorflow import keras
import numpy as np
import pandas as pd

from attention_layer import get_bahdanau_attention_class
from wq_common import (ROOT, SITE_NAMES, STATUS_ORDER, build_windows, evaluate,
                       save_results, save_test_predictions, SENSORS)

warnings.filterwarnings("ignore")
BahdanauAttention = get_bahdanau_attention_class()

SEQ_DIR = ROOT / "data" / "seq"
ART_DIR = ROOT / "artifacts"
MODELS_DIR = ROOT / "models"
PLOTS_DIR = ROOT / "reports" / "eda_plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    # name:               (inference file,           training file,       has attention)
    "Plain LSTM":         ("lstm_seq.keras",          "lstm_seq.keras",    False),
    "Adaptive Bi-GRU":    ("bigru_attn_infer.keras",  "bigru_attn.keras",  True),
    "Adaptive Bi-LSTM":   ("lstm_attn_infer.keras",   "lstm_attn.keras",   True),
}


def load(fname):
    return keras.models.load_model(MODELS_DIR / fname, custom_objects={"BahdanauAttention": BahdanauAttention},
                                   compile=False)


def run(model, X, site):
    out = model.predict([X, site.reshape(-1, 1).astype(np.float32)], verbose=0, batch_size=2048)
    if isinstance(out, (list, tuple)):
        return out[0], out[1]
    return out, None


def heatmaps(attn, y, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    W = attn.shape[1]
    for c, cname in enumerate(STATUS_ORDER):
        idx = np.where(y == c)[0][:5]
        if len(idx) == 0:
            continue
        fig, ax = plt.subplots(figsize=(8, 2.4))
        im = ax.imshow(attn[idx], aspect="auto", cmap="YlOrRd", vmin=0)
        ax.set_xticks(range(W), [f"t-{W - 1 - i}" for i in range(W)])
        ax.set_yticks(range(len(idx)), [f"window {i + 1}" for i in range(len(idx))])
        ax.set_title(f"Attention weights - {label} - true class {cname}", fontsize=10)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"attn_{label.lower().replace(' ', '_').replace('-', '')}_{cname.lower().replace(' ', '_')}.png", dpi=150)
        plt.close(fig)


def main():
    print("\n### 07_evaluate_sequence_models.py")
    X = {s: np.load(SEQ_DIR / f"X_{s}_seq.npy") for s in ("val", "test")}
    S = {s: np.load(SEQ_DIR / f"X_{s}_site.npy") for s in ("val", "test")}
    Y = {s: np.load(SEQ_DIR / f"y_{s}_seq.npy").astype(int) for s in ("val", "test")}
    site_names = np.load(SEQ_DIR / "sites_test_seq.npy", allow_pickle=True)
    meta = json.loads((SEQ_DIR / "split_meta.json").read_text())

    # which test row does each window end on? (for the common-rows benchmark)
    d = pd.read_parquet(ROOT / "data" / "dates_test.parquet")
    yt = pd.read_parquet(ROOT / "data" / "y_test.parquet")["Status_enc"].values
    Xt = pd.read_parquet(ROOT / "data" / "X_test.parquet")[SENSORS].values
    _, _, y_chk, _, end_idx = build_windows(Xt, yt, d.Date.values, d.Site.values, meta["window_len"])
    assert np.array_equal(y_chk, Y["test"]), "data/seq is out of date -- rerun 05_windowing.py"

    logs = {}
    log_path = ART_DIR / "seq_training_log.json"
    if log_path.exists():
        logs = {e["model"]: e for e in json.loads(log_path.read_text())}

    results = []
    for name, (infer_file, train_file, has_attn) in MODELS.items():
        if not (MODELS_DIR / infer_file).exists():
            print(f"  [MISSING] {infer_file} -- skipping {name}")
            continue
        model = load(infer_file)
        p_test, attn = run(model, X["test"], S["test"])
        # the bug in the old pipeline: the inference file did not hold the
        # trained weights. Check it does now.
        if infer_file != train_file:
            p_train_file, _ = run(load(train_file), X["test"], S["test"])
            same = np.allclose(p_test, p_train_file, atol=1e-5)
            print(f"  {name}: inference file matches trained model: {same}")
            assert same, f"{infer_file} does not match {train_file}"
        pred = p_test.argmax(1)
        save_test_predictions(ART_DIR, name, end_idx, pred, len(yt))
        log = logs.get(name, {})
        res = evaluate(Y["test"], pred, site_names, extra={
            "model": name, "model_type": "sequence",
            "train_time_sec": log.get("train_time_sec"), "epochs_run": log.get("epochs_run")})
        res["val"] = evaluate(Y["val"], run(model, X["val"], S["val"])[0].argmax(1))
        print(f"  {name:18s} test macro F1 {res['macro_f1']:.4f}  acc {res['accuracy']:.4f}  "
              f"ordinal MAE {res['ordinal_mae']:.4f} | val macro F1 {res['val']['macro_f1']:.4f}")
        results.append(res)
        if has_attn and attn is not None:
            heatmaps(attn, Y["test"], name)
    save_results(ART_DIR / "evaluation_results_sequence.json", results)


if __name__ == "__main__":
    main()
