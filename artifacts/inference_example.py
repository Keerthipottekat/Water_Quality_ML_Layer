"""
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
    print("\nClass probabilities:")
    for code_str, label in sorted(inv_enc.items(), key=lambda x: int(x[0])):
        code = int(code_str)
        if code < len(probs):
            print(f"  [{code}] {label:12s}: {probs[code]:.4f}")
