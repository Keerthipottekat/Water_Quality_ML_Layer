"""
04_export.py -- Water Quality ML Pipeline (river_water_quality)
=======================================================
Phase 10: Bundle the recommended model + scaler + label encodings into a
single deployable artifact, and write a minimal inference example.

Inputs:
  - artifacts/recommended_model.json   (written by 03_train_evaluate.py)
  - artifacts/scaler.pkl
  - artifacts/label_encodings.json
  - models/<best_model>.pkl  or  models/keras_mlp.keras

Outputs:
  - artifacts/deployable_bundle.pkl
  - artifacts/inference_example.py

Usage:
  python 04_export.py
"""

import json
import joblib
import numpy as np
from pathlib import Path
from datetime import date
import sys

# Ensure the project root is on sys.path so ordinal_classifier can be imported
# both when running directly and when inference_example.py loads the bundle.
sys.path.insert(0, str(Path(__file__).parent))
from ordinal_classifier import CumulativeLinkOrdinalClassifier  # noqa: F401  (needed for unpickling)
from wqi_regressor import WQISplineClassifier  # noqa: F401  (needed for unpickling)

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
ROOT       = Path(__file__).parent
ART_DIR    = ROOT / "artifacts"
MODELS_DIR = ROOT / "models"

MODEL_FILE_MAP = {
    "Random Forest":         MODELS_DIR / "random_forest.pkl",
    "XGBoost":               MODELS_DIR / "xgboost_model.pkl",
    "LightGBM":              MODELS_DIR / "lgbm_model.pkl",
    "Subsampled RBF SVM":    MODELS_DIR / "rbf_svm.pkl",
    "Keras MLP":             MODELS_DIR / "keras_mlp.keras",
    "WQI Spline-GAM":        MODELS_DIR / "wqi_gam_full.pkl",   # refit on all labelled rows
}
# Ordinal LR key is dynamic (includes backend name) -- handled below


def banner(msg: str):
    print("\n" + "="*70)
    print(f"  {msg}")
    print("="*70)


# -----------------------------------------------------------------------------
# LOAD ARTIFACTS
# -----------------------------------------------------------------------------
def load_recommendation() -> dict:
    rec_path = ART_DIR / "recommended_model.json"
    if not rec_path.exists():
        raise FileNotFoundError(
            f"Recommendation file not found: {rec_path}\n"
            "Run 03_train_evaluate.py first."
        )
    with open(rec_path) as f:
        rec = json.load(f)
    print(f"  Recommended model : {rec['model_name']}")
    print(f"  Macro F1          : {rec['macro_f1']}")
    print(f"  Ordinal MAE       : {rec['ordinal_mae']}")
    return rec


def load_model(model_name: str):
    """Load the saved model by name."""
    # Check direct map
    for key, path in MODEL_FILE_MAP.items():
        if key.lower() in model_name.lower():
            if path.suffix == ".keras":
                try:
                    from tensorflow import keras
                    model = keras.models.load_model(path)
                    print(f"  Loaded Keras model from {path}")
                    return model, path
                except Exception as e:
                    raise RuntimeError(f"Could not load Keras model: {e}")
            else:
                model = joblib.load(path)
                print(f"  Loaded model from {path}")
                return model, path

    # Try ordinal LR
    ord_path = MODELS_DIR / "ordinal_lr.pkl"
    if ord_path.exists() and "ordinal" in model_name.lower():
        model = joblib.load(ord_path)
        print(f"  Loaded ordinal LR from {ord_path}")
        return model, ord_path

    raise FileNotFoundError(
        f"No model file found for '{model_name}'. "
        f"Available files: {list(MODELS_DIR.glob('*'))}"
    )


# -----------------------------------------------------------------------------
# BUNDLE
# -----------------------------------------------------------------------------
def create_bundle(rec: dict, model, model_path: Path,
                  scaler, enc: dict) -> dict:
    bundle = {
        # Core inference objects
        "model":              model,
        "scaler":             scaler,
        "label_encodings":    enc,

        # Metadata for downstream inference code
        "model_name":         rec["model_name"],
        "model_file":         str(model_path),
        "feature_order":      enc["feature_order"],
        "status_classes":     enc["status_inverse"],   # int -> label
        "site_encoding":      enc["site"],              # str -> int
        "trained_on":         str(date.today()),

        # Evaluation summary (for traceability)
        "eval_macro_f1":      rec["macro_f1"],
        "eval_ordinal_mae":   rec["ordinal_mae"],

        # Preprocessing notes
        "preprocessing_notes": (
            "1. WQI is the target of the WQI Spline-GAM, never an input. "
            "2. Encode Site: Ganga=0, Sangam=1 (with-site variant only). "
            "3. Apply scaler.transform() to feature array. "
            "4. Features in order: feature_order key above."
        ),
    }
    return bundle


# -----------------------------------------------------------------------------
# WRITE INFERENCE EXAMPLE
# -----------------------------------------------------------------------------
INFERENCE_CODE = '''"""
inference_example.py -- river_water_quality
====================================
Minimal example: load the deployable bundle and predict water quality status
from a single new sensor reading.

Usage:
  python inference_example.py
"""

import joblib
import numpy as np
import sys
from pathlib import Path

# Add project root to path so the ordinal classifier class can be unpickled.
# Adjust this if you deploy the project to a different location.
_PROJECT_ROOT = Path(__file__).parent.parent   # artifacts/ -> project root
sys.path.insert(0, str(_PROJECT_ROOT))
from ordinal_classifier import CumulativeLinkOrdinalClassifier  # noqa: F401
from wqi_regressor import WQISplineClassifier  # noqa: F401

BUNDLE_PATH = Path(__file__).parent / "deployable_bundle.pkl"

# -- Load bundle ---------------------------------------------------------------
bundle   = joblib.load(BUNDLE_PATH)
model    = bundle["model"]
scaler   = bundle["scaler"]
enc      = bundle["label_encodings"]
features = bundle["feature_order"]   # ['DO', 'pH', 'ORP', 'Cond', 'Temp', 'Site_enc']
inv_enc  = bundle["status_classes"]  # {0: 'Excellent', ..., 4: 'Very Poor'}
site_enc = bundle["site_encoding"]   # {'Ganga': 0, 'Sangam': 1}

print(f"Loaded model : {bundle['model_name']}")
print(f"Trained on   : {bundle['trained_on']}")
print(f"Macro F1     : {bundle['eval_macro_f1']}")
print(f"Ordinal MAE  : {bundle['eval_ordinal_mae']}")
print()

# -- New sensor reading --------------------------------------------------------
# Replace these values with real IoT readings
new_reading = {
    "DO":   8.5,          # Dissolved Oxygen (mg/L)
    "pH":   7.8,          # pH (dimensionless, 0-14)
    "ORP":  0.12,         # Oxidation-Reduction Potential (V)
                          # NOTE: Libelium kit outputs in Volts. Range ?1.999 V.
    "Cond": 450.0,        # Conductivity (?S/cm)
    "Temp": 25.0,         # Temperature (?C)
    "Site": "Ganga",      # "Ganga" or "Sangam"
}

# -- Input Validation ----------------------------------------------------------
BOUNDS = {
    "DO":   (0.0,  20.0),
    "pH":   (0.0,  14.0),
    "ORP":  (-1.999, 1.999),
    "Cond": (0.0, 10000.0),
    "Temp": (0.0, 100.0),
}
for sensor, (lo, hi) in BOUNDS.items():
    if sensor not in new_reading:
        continue
    val = new_reading[sensor]
    if not (lo <= val <= hi):
        raise ValueError(
            f"Sensor '{sensor}' value {val} outside valid range [{lo}, {hi}]."
        )

# -- Preprocess ----------------------------------------------------------------
site_name = new_reading["Site"]
if site_name not in site_enc:
    raise ValueError(
        f"Site '{site_name}' not seen during training. Known: {list(site_enc.keys())}"
    )
site_encoded = site_enc[site_name]

raw = np.array([[
    new_reading["DO"],
    new_reading["pH"],
    new_reading["ORP"],
    new_reading["Cond"],
    new_reading["Temp"],
    site_encoded,
]], dtype=float)

# Scale (using the fitted scaler from training)
raw_scaled = scaler.transform(raw)

# -- Predict -------------------------------------------------------------------
pred_code  = int(model.predict(raw_scaled)[0])
pred_label = inv_enc[str(pred_code)]   # JSON keys are strings after load

print(f"Input reading : {new_reading}")
print(f"Predicted Status Code : {pred_code}")
print(f"Predicted Status Label: {pred_label}")
if hasattr(model, "predict_wqi"):
    print(f"Estimated WQI         : {model.predict_wqi(raw_scaled)[0]:.1f}")

# If the model supports probability estimates:
if hasattr(model, "predict_proba"):
    probs = model.predict_proba(raw_scaled)[0]
    print("\\nClass probabilities:")
    for code_str, label in sorted(inv_enc.items(), key=lambda x: int(x[0])):
        code = int(code_str)
        if code < len(probs):
            print(f"  [{code}] {label:12s}: {probs[code]:.4f}")
'''


def write_inference_example():
    path = ART_DIR / "inference_example.py"
    path.write_text(INFERENCE_CODE, encoding="utf-8")
    print(f"  Saved inference example -> {path}")


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    print("\n" + "#"*70)
    print("  river_water_quality  |  04_export.py")
    print("#"*70)

    banner("STEP 1 -- Load recommendation")
    rec = load_recommendation()

    banner("STEP 2 -- Load model, scaler, encodings")
    model, model_path = load_model(rec["model_name"])
    scaler = joblib.load(ART_DIR / "scaler.pkl")
    with open(ART_DIR / "label_encodings.json") as f:
        enc = json.load(f)
    print(f"  Scaler loaded [OK]")
    print(f"  Encodings loaded [OK]  (features: {enc['feature_order']})")

    banner("STEP 3 -- Create deployable bundle")
    bundle = create_bundle(rec, model, model_path, scaler, enc)

    bundle_path = ART_DIR / "deployable_bundle.pkl"
    joblib.dump(bundle, bundle_path, compress=3)
    size_mb = bundle_path.stat().st_size / 1024**2
    print(f"  Saved bundle -> {bundle_path}  ({size_mb:.2f} MB)")

    banner("STEP 4 -- Write inference example")
    write_inference_example()

    print("\n" + "#"*70)
    print("  04_export.py COMPLETE")
    print(f"  Deployable bundle : {bundle_path}")
    print(f"  Inference example : {ART_DIR / 'inference_example.py'}")
    print("#"*70 + "\n")


if __name__ == "__main__":
    main()
