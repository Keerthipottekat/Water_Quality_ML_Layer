"""
predict_server.py — river_water_quality live prediction server (no-site model)
=========================================================
Drop this file into your river_water_quality/ folder, next to ordinal_classifier.py
and the artifacts_no_site/ + models_no_site/ folders (it needs all three to
load the model).

What it does: a small local web server that loads the recommended model
(named in artifacts_no_site/recommended_model.json, written by
11_benchmark.py -- currently the WQI Spline-GAM, models_no_site/wqi_gam_full.pkl)
and answers prediction requests from the River Monitor web page, live, while
you're at the river. It runs on your laptop, not on the ESP32 -- the ESP32's
browser page calls this server directly over Wi-Fi.

WHY THE NO-SITE MODEL: the with-site models were trained with a "Site"
feature (Ganga/Sangam) that your new Kerala river isn't either of. The no-site
models use only DO, pH, ORP, Cond (EC) and Temp. Current scores are in
reports/benchmark.md (held-out days, plus a "new river" check where each model
is trained on one site and tested on the other). Still, no model has ever seen
a sample from your actual river, so treat predictions as indicative rather
than precise and say so if you present results.

SETUP (one-time):
    conda activate river_water_quality
    pip install flask flask-cors

RUN (every time you go out to sample):
    conda activate river_water_quality
    python predict_server.py

  Your laptop must be joined to the SAME Wi-Fi network as the ESP32
  (e.g. join the "RiverMonitor" hotspot from your laptop too, not just
  your phone). The script prints the IP address(es) to type into the
  "Server IP" box on the River Monitor page — usually something like
  192.168.4.2 when you're on the ESP32's own hotspot.

ENDPOINTS:
    GET  /health   -> {"ok": true, "model": "..."}
    POST /predict  body: {"DO":8.5, "pH":7.8, "ORP":0.12, "Cond":450, "Temp":25}
                   -> {"status": "Good", "code": 1, "probabilities": {...}, "wqi": 14.2}
                      ("wqi" only for models that estimate the index)
"""
import json
import socket
import sys
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

_THIS_DIR = Path(__file__).parent
sys.path.insert(0, str(_THIS_DIR))
from ordinal_classifier import CumulativeLinkOrdinalClassifier  # noqa: F401  (needed to unpickle the model)
from wqi_regressor import WQISplineClassifier  # noqa: F401  (needed to unpickle the model)

ARTIFACTS_DIR = _THIS_DIR / "artifacts_no_site"
MODELS_DIR = _THIS_DIR / "models_no_site"

RECOMMENDED_PATH = ARTIFACTS_DIR / "recommended_model.json"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
LABEL_ENCODINGS_PATH = ARTIFACTS_DIR / "label_encodings.json"

# Maps the human-readable model_name in recommended_model.json to its file
# in models_no_site/ — add to this if you ever point recommended_model.json
# at a different model.
MODEL_FILES = {
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost_model.pkl",
    "LightGBM": "lgbm_model.pkl",
    "Ordinal LR (sklearn-cumulative-link)": "ordinal_lr.pkl",
    "Subsampled RBF SVM": "rbf_svm.pkl",
    "WQI Spline-GAM": "wqi_gam_full.pkl",
}

BOUNDS = {
    "DO":   (0.0, 20.0),       # mg/L
    "pH":   (0.0, 14.0),
    "ORP":  (-1.999, 1.999),   # V
    "Cond": (0.0, 10000.0),    # uS/cm
    "Temp": (0.0, 100.0),      # deg C
}

print(f"Reading recommended model from {RECOMMENDED_PATH} ...")
recommended = json.loads(RECOMMENDED_PATH.read_text())
model_name = recommended["model_name"]
model_file = recommended.get("model_file") or MODEL_FILES.get(model_name)
if model_file is None:
    sys.exit(f"Don't know which file holds model '{model_name}' — add it to MODEL_FILES in predict_server.py.")

print(f"Loading model '{model_name}' (macro F1 {recommended.get('macro_f1')}) from {MODELS_DIR / model_file} ...")
model = joblib.load(MODELS_DIR / model_file)
scaler = joblib.load(SCALER_PATH)
label_encodings = json.loads(LABEL_ENCODINGS_PATH.read_text())
inv_enc = label_encodings["status_inverse"]       # {"0": "Excellent", ...}
feature_order = label_encodings["feature_order"]  # ["DO", "pH", "ORP", "Cond", "Temp"]
training_range = label_encodings["training_range"]  # {"DO": [min, max], ...}
print(f"Loaded. Feature order: {feature_order}")

app = Flask(__name__)
CORS(app)  # the River Monitor page is served from the ESP32 (a different origin) — allow it to call this


@app.route("/health")
def health():
    return jsonify(ok=True, model=model_name)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True, silent=True) or {}

    missing = [k for k in feature_order if k not in data]
    if missing:
        return jsonify(error=f"Missing fields: {missing}"), 400

    for key in feature_order:
        lo, hi = BOUNDS[key]
        try:
            val = float(data[key])
        except (TypeError, ValueError):
            return jsonify(error=f"'{key}' must be a number"), 400
        if not (lo <= val <= hi):
            return jsonify(error=f"'{key}'={val} outside valid range [{lo}, {hi}]"), 400

    # no class for values the model never saw: it would still answer confidently
    unseen = []
    for key in feature_order:
        lo, hi = training_range[key]
        if not (lo <= float(data[key]) <= hi):
            unseen.append(f"{key} {float(data[key]):g} (seen {lo:g} to {hi:g})")
    if unseen:
        return jsonify(error=f"Cannot judge: outside the training data: {', '.join(unseen)}"), 400

    raw = np.array([[float(data[key]) for key in feature_order]], dtype=float)

    raw_scaled = scaler.transform(raw)
    pred_code = int(model.predict(raw_scaled)[0])
    pred_label = inv_enc[str(pred_code)]

    result = {"status": pred_label, "code": pred_code}

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(raw_scaled)[0]
        result["probabilities"] = {
            inv_enc[code_str]: round(float(probs[int(code_str)]), 4)
            for code_str in sorted(inv_enc.keys(), key=int)
            if int(code_str) < len(probs)
        }

    if hasattr(model, "predict_wqi"):
        result["wqi"] = round(float(model.predict_wqi(raw_scaled)[0]), 1)

    return jsonify(result)


def local_ips():
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.append(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    try:
        hostname = socket.gethostname()
        for ip in socket.gethostbyname_ex(hostname)[2]:
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except Exception:
        pass
    return ips


if __name__ == "__main__":
    print("\n=== River Monitor prediction server (no-site model) ===")
    print("Put one of these IPs into the 'Server IP' box on the River Monitor page:")
    for ip in local_ips():
        print(f"  {ip}")
    print("(Nothing listed, or none work from the ESP32's network? Run 'ipconfig' yourself")
    print(" and look for the IP on whichever Wi-Fi adapter is joined to RiverMonitor.)\n")
    app.run(host="0.0.0.0", port=5000)
