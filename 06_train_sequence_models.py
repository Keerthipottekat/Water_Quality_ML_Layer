"""
06_train_sequence_models.py -- Water Quality ML Pipeline (river_water_quality)
======================================================================
Phase 12: Train three Keras/TensorFlow sequence models on sliding-window data.

Models:
  1. Plain LSTM baseline        -> models/lstm_seq.keras
  2. Adaptive Bi-GRU + Attention -> models/bigru_attn.keras
  3. Adaptive Bi-LSTM + Attention -> models/lstm_attn.keras

GPU Usage:
  - Attempts GPU training on every model (up to GPU_ATTEMPTS tries).
  - On native Windows, TF >= 2.11 does NOT support CUDA natively.
    Install tensorflow-directml-plugin for GPU via DX12, or use WSL2.
  - If GPU unavailable after GPU_ATTEMPTS, falls back to CPU automatically.
  - GPU/CPU status is printed at startup and per-model.

Outputs:
  - models/lstm_seq.keras
  - models/bigru_attn.keras
  - models/lstm_attn.keras
  - artifacts/seq_training_log.json  (loss/val curves + wall-clock per model)
  - artifacts/attn_weights_sample.npy (attention weights -- 30 test examples,
    shape (2_models, 30, WINDOW_LEN) -- first axis: [bigru, lstm_attn])

Usage:
  python 06_train_sequence_models.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress TF C-level spam

import sys
import json
import time
import warnings
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT      = Path(__file__).parent
DATA_DIR  = ROOT / "data"
SEQ_DIR   = DATA_DIR / "seq"
ART_DIR   = ROOT / "artifacts"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
N_CLASSES     = 5
RANDOM_STATE  = 42
GPU_ATTEMPTS  = 5      # number of GPU-init retries before CPU fallback

# Architecture (modest -- 5-6 features, moderate dataset)
LSTM_UNITS    = 64     # hidden units for plain LSTM
GRU_UNITS     = 64     # hidden units for Bi-GRU
LSTM2_UNITS   = 64     # hidden units for Bi-LSTM attn
DROPOUT       = 0.3
REC_DROPOUT   = 0.2

# Training (epoch caps lowered from 150/20/8 so CPU-only training stays practical;
# runs that stop early show the cap was not the limiting factor)
BATCH_SIZE    = 128
MAX_EPOCHS    = 60
PATIENCE_ES   = 10     # early stopping patience (on val macro-F1)
PATIENCE_LR   = 5      # ReduceLROnPlateau patience
LR_FACTOR     = 0.5
MIN_LR        = 1e-6
INIT_LR       = 1e-3   # slightly higher LR to aid convergence

# How many test examples to save attention weights for
N_ATTN_SAMPLES = 30


def banner(msg: str):
    print("\n" + "="*70)
    print(f"  {msg}")
    print("="*70)


# -----------------------------------------------------------------------------
# GPU SETUP
# -----------------------------------------------------------------------------
def setup_gpu(attempt: int = 1) -> bool:
    """Try to configure GPU. Returns True if GPU is available."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"  [GPU] Detected {len(gpus)} GPU(s): {[g.name for g in gpus]}")
            print(f"  [GPU] Memory growth enabled. Training will use GPU.")
            return True
        else:
            print(f"  [GPU] Attempt {attempt}/{GPU_ATTEMPTS}: No GPU detected by TensorFlow.")
            print(f"  [GPU] Note: Native Windows + TF>=2.11 requires tensorflow-directml-plugin "
                  f"or WSL2 for GPU. Current build: CPU-only.")
            return False
    except Exception as e:
        print(f"  [GPU] Error during GPU setup (attempt {attempt}): {e}")
        return False


# -----------------------------------------------------------------------------
# DATA LOADING
# -----------------------------------------------------------------------------
def load_seq_data():
    banner("Loading sequence window data")
    X_train = np.load(SEQ_DIR / "X_train_seq.npy")
    Xs_train = np.load(SEQ_DIR / "X_train_site.npy")
    y_train  = np.load(SEQ_DIR / "y_train_seq.npy")

    X_val  = np.load(SEQ_DIR / "X_val_seq.npy")
    Xs_val = np.load(SEQ_DIR / "X_val_site.npy")
    y_val  = np.load(SEQ_DIR / "y_val_seq.npy")

    X_test  = np.load(SEQ_DIR / "X_test_seq.npy")
    Xs_test = np.load(SEQ_DIR / "X_test_site.npy")
    y_test  = np.load(SEQ_DIR / "y_test_seq.npy")

    with open(SEQ_DIR / "split_meta.json") as f:
        meta = json.load(f)

    print(f"  X_train  : {X_train.shape}  (windows, timesteps, features)")
    print(f"  Xs_train : {Xs_train.shape} (site encoding)")
    print(f"  y_train  : {y_train.shape}")
    print(f"  X_val    : {X_val.shape}")
    print(f"  X_test   : {X_test.shape}")
    print(f"  Window length: {meta['window_len']}")

    return (X_train, Xs_train, y_train,
            X_val,   Xs_val,   y_val,
            X_test,  Xs_test,  y_test,
            meta)


def get_class_weights(y: np.ndarray) -> dict:
    from wq_common import class_weights
    return class_weights(y)


# -----------------------------------------------------------------------------
# MACRO-F1 KERAS METRIC
# -----------------------------------------------------------------------------
def make_macro_f1_callback(X_val_seq, Xs_val, y_val, model_ref_holder, log_holder, model_label):
    """Returns a callback that appends macro-F1 to log_holder each epoch.
    For attention models, handles the dual-output by taking outputs[0].
    """
    import tensorflow as tf
    from sklearn.metrics import f1_score

    class MacroF1History(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            raw = self.model.predict([X_val_seq, Xs_val.reshape(-1,1)], verbose=0)
            # Handle single or dual output
            logits = raw[0] if isinstance(raw, (list, tuple)) else raw
            y_pred = np.argmax(logits, axis=1)
            mf1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
            logs["val_macro_f1"] = mf1
            # Also store in log_holder
            entry = {
                "epoch":         epoch + 1,
                "loss":          float(logs.get("loss", logs.get("output_loss", 0))),
                "val_loss":      float(logs.get("val_loss", logs.get("val_output_loss", 0))),
                "val_macro_f1":  float(mf1),
            }
            log_holder.append(entry)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  [{model_label}] Epoch {epoch+1}: val_macro_f1={mf1:.4f}")

    return MacroF1History()


# -----------------------------------------------------------------------------
# BAHDANAU ATTENTION LAYER
# -----------------------------------------------------------------------------
def build_attention_layer():
    """Additive (Bahdanau) attention -- the shared definition in attention_layer.py.

    FIX: this used to be a private copy whose get_config() did not save `units`,
    so the saved models could not be reloaded and a separate re-save script had
    to rebuild them -- copying weights by layer NAME, which silently skipped the
    attention and dense layers (left at random init). Using the shared class
    means the inference model saved below loads directly with the trained weights.
    """
    sys.path.insert(0, str(ROOT))
    from attention_layer import get_bahdanau_attention_class
    return get_bahdanau_attention_class()


# -----------------------------------------------------------------------------
# MODEL 1 -- PLAIN LSTM BASELINE
# -----------------------------------------------------------------------------
def build_lstm(window_len: int, n_features: int):
    import tensorflow as tf
    from tensorflow import keras
    tf.random.set_seed(RANDOM_STATE)

    seq_inp  = keras.Input(shape=(window_len, n_features), name="seq_input")
    site_inp = keras.Input(shape=(1,), name="site_input")

    x = keras.layers.LSTM(LSTM_UNITS, return_sequences=True,
                          dropout=DROPOUT, recurrent_dropout=0.0)(seq_inp)
    x = keras.layers.LSTM(LSTM_UNITS // 2,
                          dropout=DROPOUT, recurrent_dropout=0.0)(x)

    x = keras.layers.Concatenate()([x, site_inp])
    x = keras.layers.Dense(64, activation="relu")(x)
    x = keras.layers.Dropout(DROPOUT)(x)
    out = keras.layers.Dense(N_CLASSES, activation="softmax", name="output")(x)

    model = keras.Model(inputs=[seq_inp, site_inp], outputs=out, name="LSTM_baseline")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=INIT_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# -----------------------------------------------------------------------------
# MODEL 2 -- ADAPTIVE BI-GRU + ATTENTION
# -----------------------------------------------------------------------------
def build_bigru_attn(window_len: int, n_features: int):
    import tensorflow as tf
    from tensorflow import keras
    tf.random.set_seed(RANDOM_STATE)

    BahdanauAttention = build_attention_layer()

    seq_inp  = keras.Input(shape=(window_len, n_features), name="seq_input")
    site_inp = keras.Input(shape=(1,), name="site_input")

    x = keras.layers.Bidirectional(
        keras.layers.GRU(GRU_UNITS, return_sequences=True,
                         dropout=DROPOUT, recurrent_dropout=0.0)
    )(seq_inp)

    attn_layer = BahdanauAttention(GRU_UNITS * 2, name="attention")
    context, attn_weights = attn_layer(x)

    x = keras.layers.Concatenate()([context, site_inp])
    x = keras.layers.Dense(64, activation="relu")(x)
    x = keras.layers.Dropout(DROPOUT)(x)
    out = keras.layers.Dense(N_CLASSES, activation="softmax", name="output")(x)

    # TRAINING model: single output (classification only) — class_weight compatible
    train_model = keras.Model(
        inputs=[seq_inp, site_inp],
        outputs=out,
        name="Bi_GRU_Attention_train"
    )
    train_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=INIT_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # INFERENCE model: dual output (classification + attention weights)
    infer_model = keras.Model(
        inputs=[seq_inp, site_inp],
        outputs=[out, attn_weights],
        name="Bi_GRU_Attention"
    )

    return train_model, infer_model


# -----------------------------------------------------------------------------
# MODEL 3 -- ADAPTIVE BI-LSTM + ATTENTION
# -----------------------------------------------------------------------------
def build_bilstm_attn(window_len: int, n_features: int):
    import tensorflow as tf
    from tensorflow import keras
    tf.random.set_seed(RANDOM_STATE)

    BahdanauAttention = build_attention_layer()

    seq_inp  = keras.Input(shape=(window_len, n_features), name="seq_input")
    site_inp = keras.Input(shape=(1,), name="site_input")

    x = keras.layers.Bidirectional(
        keras.layers.LSTM(LSTM2_UNITS, return_sequences=True,
                          dropout=DROPOUT, recurrent_dropout=0.0)
    )(seq_inp)

    attn_layer = BahdanauAttention(LSTM2_UNITS * 2, name="attention")
    context, attn_weights = attn_layer(x)

    x = keras.layers.Concatenate()([context, site_inp])
    x = keras.layers.Dense(64, activation="relu")(x)
    x = keras.layers.Dropout(DROPOUT)(x)
    out = keras.layers.Dense(N_CLASSES, activation="softmax", name="output")(x)

    # TRAINING model: single output
    train_model = keras.Model(
        inputs=[seq_inp, site_inp],
        outputs=out,
        name="Bi_LSTM_Attention_train"
    )
    train_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=INIT_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # INFERENCE model: dual output
    infer_model = keras.Model(
        inputs=[seq_inp, site_inp],
        outputs=[out, attn_weights],
        name="Bi_LSTM_Attention"
    )

    return train_model, infer_model


# -----------------------------------------------------------------------------
# TRAINING HELPER (unified for all 3 models)
# -----------------------------------------------------------------------------
def train_model(model, model_label: str,
                X_train, Xs_train, y_train,
                X_val,   Xs_val,   y_val,
                cw_dict: dict, has_attention: bool,
                save_path: Path) -> dict:
    """
    Train a model with EarlyStopping (on val_macro_f1) + ReduceLROnPlateau.
    For attention models: the train_model has single output, so class_weight works.
    save_path receives the INFERENCE model (which has dual output).
    Returns training log dict.
    """
    import tensorflow as tf
    from tensorflow import keras

    site_train = Xs_train.reshape(-1, 1).astype(np.float32)
    site_val   = Xs_val.reshape(-1, 1).astype(np.float32)

    # All models now have single output for training -> y targets are plain arrays
    y_train_inp = y_train
    y_val_inp   = y_val

    log_holder = []
    macro_f1_cb = make_macro_f1_callback(X_val, Xs_val, y_val, model, log_holder, model_label)

    # Early stop on val_macro_f1 (higher = better)
    es_cb = keras.callbacks.EarlyStopping(
        monitor="val_macro_f1", patience=PATIENCE_ES,
        restore_best_weights=True, verbose=1, mode="max"
    )
    lr_cb = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=LR_FACTOR, patience=PATIENCE_LR,
        min_lr=MIN_LR, verbose=1
    )
    callbacks = [macro_f1_cb, es_cb, lr_cb]  # macro_f1_cb MUST run before es_cb each epoch

    cw_keras = {int(k): float(v) for k, v in cw_dict.items()}

    t0 = time.time()
    history = model.fit(
        [X_train, site_train],
        y_train_inp,
        validation_data=([X_val, site_val], y_val_inp),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=cw_keras,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed = time.time() - t0
    epochs_run = len(history.history.get("loss", []))
    best_epoch = max(1, epochs_run - PATIENCE_ES)

    print(f"\n  [{model_label}] Training complete in {elapsed:.1f}s, "
          f"{epochs_run} epochs run (best ~epoch {best_epoch})")

    model.save(save_path)
    print(f"  [{model_label}] Saved -> {save_path}")

    return {
        "model":          model_label,
        "train_time_sec": round(elapsed, 1),
        "epochs_run":     epochs_run,
        "best_epoch":     best_epoch,
        "epoch_log":      log_holder,
    }


# -----------------------------------------------------------------------------
# SAVE ATTENTION WEIGHTS
# -----------------------------------------------------------------------------
def save_attention_weights(attn_models: list, model_labels: list,
                           X_test, Xs_test, y_test):
    """
    Save attention weights for up to N_ATTN_SAMPLES test examples.
    Tries to include examples from each class if available.
    """
    import tensorflow as tf

    site_test = Xs_test.reshape(-1, 1).astype(np.float32)

    # Pick representative samples: up to N_ATTN_SAMPLES//N_CLASSES per class
    selected_idx = []
    per_class = N_ATTN_SAMPLES // N_CLASSES
    for cls in range(N_CLASSES):
        cls_idx = np.where(y_test == cls)[0]
        if len(cls_idx) > 0:
            take = min(per_class, len(cls_idx))
            selected_idx.extend(cls_idx[:take].tolist())

    # Pad to N_ATTN_SAMPLES if needed
    remaining = N_ATTN_SAMPLES - len(selected_idx)
    if remaining > 0:
        all_idx = set(range(len(y_test)))
        already = set(selected_idx)
        extra = list(all_idx - already)[:remaining]
        selected_idx.extend(extra)

    selected_idx = selected_idx[:N_ATTN_SAMPLES]
    X_sample  = X_test[selected_idx]
    Xs_sample = site_test[selected_idx]
    y_sample  = y_test[selected_idx]

    all_attn = []
    for model, label in zip(attn_models, model_labels):
        if model is None:
            all_attn.append(np.zeros((N_ATTN_SAMPLES, X_test.shape[1])))
            continue
        # Forward pass to get attention weights (second output)
        outputs = model.predict([X_sample, Xs_sample], verbose=0)
        attn_w = outputs[1]   # (N_ATTN_SAMPLES, WINDOW_LEN)
        all_attn.append(attn_w)
        print(f"  Attention weights shape for {label}: {attn_w.shape}")

    attn_array = np.stack(all_attn, axis=0)   # (2, N_ATTN_SAMPLES, WINDOW_LEN)
    np.save(ART_DIR / "attn_weights_sample.npy", attn_array)
    np.save(ART_DIR / "attn_sample_labels.npy", y_sample)
    np.save(ART_DIR / "attn_sample_idx.npy",    np.array(selected_idx))
    print(f"  Saved attn_weights_sample.npy shape {attn_array.shape}")
    print(f"  Saved attn_sample_labels.npy, attn_sample_idx.npy")


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    print("\n" + "#"*70)
    print("  river_water_quality  |  06_train_sequence_models.py")
    print("#"*70)

    # -- GPU detection (up to GPU_ATTEMPTS tries) --------------------------
    banner("GPU Detection")
    gpu_available = False
    for attempt in range(1, GPU_ATTEMPTS + 1):
        gpu_available = setup_gpu(attempt)
        if gpu_available:
            break
        if attempt < GPU_ATTEMPTS:
            print(f"  Retrying GPU detection ({attempt}/{GPU_ATTEMPTS})...")
            time.sleep(1)

    if not gpu_available:
        print(f"\n  [GPU] All {GPU_ATTEMPTS} attempts failed. Falling back to CPU.")
        print(f"  [GPU] CPU training will be slower but functionally identical.")
        print(f"  [GPU] To enable GPU on Windows: install tensorflow-directml-plugin")
        print(f"        or use WSL2 with CUDA toolkit.")
    else:
        print(f"\n  [GPU] GPU confirmed -- training on GPU.")

    # -- Load data ----------------------------------------------------------
    (X_train, Xs_train, y_train,
     X_val,   Xs_val,   y_val,
     X_test,  Xs_test,  y_test,
     meta) = load_seq_data()

    window_len = meta["window_len"]
    n_features = X_train.shape[2]   # = 5 (SEQ_FEATURES)

    cw_dict = get_class_weights(y_train)
    print(f"\n  Class weights (balanced): {cw_dict}")

    training_log = []
    attn_models  = []
    attn_labels  = []

    # ----------------------------------------------------------------------
    # MODEL 1 -- Plain LSTM
    # ----------------------------------------------------------------------
    banner("MODEL 1 -- Plain LSTM Baseline")
    lstm_model = build_lstm(window_len, n_features)
    lstm_model.summary()

    log1 = train_model(
        lstm_model, "Plain LSTM",
        X_train, Xs_train, y_train,
        X_val,   Xs_val,   y_val,
        cw_dict, has_attention=False,
        save_path=MODELS_DIR / "lstm_seq.keras"
    )
    training_log.append(log1)

    # ----------------------------------------------------------------------
    # MODEL 2 -- Adaptive Bi-GRU + Attention
    # ----------------------------------------------------------------------
    banner("MODEL 2 -- Adaptive Bi-GRU + Bahdanau Attention")
    bigru_train, bigru_infer = build_bigru_attn(window_len, n_features)
    bigru_train.summary()

    log2 = train_model(
        bigru_train, "Adaptive Bi-GRU",
        X_train, Xs_train, y_train,
        X_val,   Xs_val,   y_val,
        cw_dict, has_attention=True,
        save_path=MODELS_DIR / "bigru_attn.keras"   # saves train_model weights
    )
    # Save inference model (dual output) with the trained weights
    bigru_infer.save(MODELS_DIR / "bigru_attn_infer.keras")
    print(f"  [Adaptive Bi-GRU] Inference model (dual output) saved -> bigru_attn_infer.keras")
    training_log.append(log2)
    attn_models.append(bigru_infer)
    attn_labels.append("Adaptive Bi-GRU")

    # ----------------------------------------------------------------------
    # MODEL 3 -- Adaptive Bi-LSTM + Attention
    # ----------------------------------------------------------------------
    banner("MODEL 3 -- Adaptive Bi-LSTM + Bahdanau Attention")
    bilstm_train, bilstm_infer = build_bilstm_attn(window_len, n_features)
    bilstm_train.summary()

    log3 = train_model(
        bilstm_train, "Adaptive Bi-LSTM",
        X_train, Xs_train, y_train,
        X_val,   Xs_val,   y_val,
        cw_dict, has_attention=True,
        save_path=MODELS_DIR / "lstm_attn.keras"    # saves train_model weights
    )
    # Save inference model (dual output)
    bilstm_infer.save(MODELS_DIR / "lstm_attn_infer.keras")
    print(f"  [Adaptive Bi-LSTM] Inference model (dual output) saved -> lstm_attn_infer.keras")
    training_log.append(log3)
    attn_models.append(bilstm_infer)
    attn_labels.append("Adaptive Bi-LSTM")


    # -- Save training log --------------------------------------------------
    log_path = ART_DIR / "seq_training_log.json"
    with open(log_path, "w") as f:
        json.dump(training_log, f, indent=2)
    print(f"\n  Saved training log -> {log_path}")

    # -- Save attention weights ---------------------------------------------
    banner("Saving Attention Weights")
    save_attention_weights(attn_models, attn_labels, X_test, Xs_test, y_test)

    # -- Summary -----------------------------------------------------------
    banner("Training Summary")
    print(f"  {'Model':<25} {'Epochs':>8} {'Time (s)':>10}")
    print(f"  {'-'*45}")
    for log in training_log:
        print(f"  {log['model']:<25} {log['epochs_run']:>8} {log['train_time_sec']:>10.1f}")

    print("\n" + "#"*70)
    print("  06_train_sequence_models.py COMPLETE")
    print("  Next step: python 07_evaluate_sequence_models.py")
    print("#"*70 + "\n")


if __name__ == "__main__":
    main()
