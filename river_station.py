"""
river_station.py — River Monitor ground station
================================================
One program. Run it on the lab laptop and it does everything:

  1. Reads the ESP32 (USB cable or Wi-Fi, whichever it finds)
  2. Serves a dashboard at http://localhost:8000 where you type DO and ORP
  3. Runs the water-quality model on every reading
  4. Pushes ALL values to Blynk Cloud over HTTPS
  5. Logs every saved sample to a CSV

WHY THE LAPTOP PUSHES TO BLYNK, NOT THE ESP32
----------------------------------------------
The university Wi-Fi shows a login page in a browser after you connect (a
"captive portal"). An ESP32 has no browser, so it can never get through it and
can never reach Blynk on campus. Your laptop is already logged in, so it can.
This program reads the ESP32 over a cable or its own hotspot — neither of which
needs internet — and relays everything to Blynk through the laptop's connection.

That means the ESP32 does not need internet anywhere, and the behaviour is
identical at home and at the university. The trade-off: Blynk only updates
while this program is running.

SETUP (one time)
----------------
    pip install -r requirements.txt

    Then open config.json and put your Blynk auth token in it.
    Find it in Blynk Console -> Devices -> your device -> Device Info.

RUN
---
    python river_station.py

    Then open http://localhost:8000 in a browser.

    No hardware in front of you? Run with fake readings to see the dashboard:
        python river_station.py --demo

HOW IT FINDS THE ESP32
----------------------
In this order, and it keeps retrying if the board is unplugged:
  1. The address in config.json, if you set esp32_url
  2. http://192.168.4.1   (the board's own "RiverMonitor" hotspot)
  3. Any USB serial port that is printing the expected sensor lines

So you can move between the cable and the hotspot without editing anything.
"""
import argparse
import csv
import json
import math
import os
import random
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import requests
from flask import Flask, Response, jsonify, request, send_from_directory

THIS_DIR = Path(__file__).parent
CONFIG_PATH = THIS_DIR / "config.json"
LOG_PATH = THIS_DIR / "samples.csv"
START_TIME = time.time()

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "blynk_token": "",
    "blynk_server": "https://blynk.cloud",
    "esp32_url": "",
    "serial_port": "auto",
    "serial_baud": 115200,
    "poll_interval_s": 2,
    "push_interval_s": 30,
    "wq_ml_dir": "../river_water_quality",
    "http_port": 8000,
    "level_wet_mv": 150,
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text()))
        except Exception as e:
            print(f"  config.json could not be read ({e}); using defaults")
    else:
        CONFIG_PATH.write_text(json.dumps(DEFAULT_CONFIG, indent=2))
        print(f"  Wrote a starter config to {CONFIG_PATH} — put your Blynk token in it.")
    return cfg


CFG = load_config()

# Virtual pin map — must match the datastreams in the Blynk template.
PINS = {
    "ph": "v0",
    "temp": "v1",
    "ec": "v2",
    "level": "v3",
    "do": "v4",
    "orp": "v5",
    "status": "v6",
    "tds": "v7",
    "probe": "v8",
}

# The model's valid input ranges. A reading outside these is refused rather than
# silently clipped, because a clipped value produces a confident wrong answer.
BOUNDS = {
    "DO": (0.0, 20.0),
    "pH": (0.0, 14.0),
    "ORP": (-1.999, 1.999),
    "Cond": (0.0, 10000.0),
    "Temp": (0.0, 100.0),
}


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------
class Model:
    """Loads the no-site water-quality model. Degrades gracefully: if the
    model can't be found the dashboard still runs and shows live readings,
    it just can't predict."""

    def __init__(self, wq_dir):
        self.ok = False
        self.name = None
        self.error = None
        self.tried_path = None
        self.searched = []
        self.feature_order = ["DO", "pH", "ORP", "Cond", "Temp"]
        self.inv_enc = {}
        self.training_range = None

        # Candidates, in order: whatever the config says, then the obvious
        # places. Relative paths resolve against THIS FILE, not the working
        # directory — otherwise the same config works or fails depending on
        # which folder you happened to run the command from.
        def resolve(d):
            p = Path(d).expanduser()
            return (p if p.is_absolute() else THIS_DIR / p).resolve()

        # The configured path first, then walk up from this file looking for a
        # folder that actually holds the model. Covers river_station living
        # inside river_water_quality, beside it, or nested a level or two down.
        search = [wq_dir] if wq_dir else []
        base = THIS_DIR.resolve()
        for up in range(4):
            here = base if up == 0 else base.parents[min(up - 1, len(base.parents) - 1)]
            search.append(here)
            search.append(here / "river_water_quality")

        candidates, seen = [], set()
        for d in search:
            if not d:
                continue
            r = resolve(d)
            if r not in seen:
                seen.add(r)
                candidates.append(r)

        self.tried_path = candidates[0]
        last_err = None
        for cand in candidates:
            try:
                self._load(cand)
                self.ok = True
                self.tried_path = cand
                if cand != candidates[0]:
                    print(f'  (config pointed elsewhere; found the model in {cand})')
                return
            except Exception as e:
                # Preserve real load errors from a folder that actually holds the model
                # instead of overwriting them with FileNotFoundError from later fallbacks.
                if (cand / "artifacts_no_site" / "recommended_model.json").exists():
                    last_err = e
                    self.tried_path = cand
                    break
                if last_err is None or not isinstance(e, FileNotFoundError):
                    last_err = e

        # Nothing worked. Say exactly where we looked, so the fix is obvious.
        self.error = str(last_err)
        self.searched = [str(c) for c in candidates]
        print(f"\n  Model NOT loaded: {last_err}")
        print("  Looked in:")
        for c in candidates:
            print(f"    - {c}")
        print("  One of those must contain ordinal_classifier.py, wqi_regressor.py, "
              "artifacts_no_site/ and models_no_site/.")
        print('  Set "wq_ml_dir" in config.json to that folder, then restart.')
        print("  The dashboard still runs, just without predictions.\n")

    def _load(self, wq_dir):
        import joblib

        if not wq_dir.exists():
            raise FileNotFoundError(f"{wq_dir} does not exist")

        # the model classes must be importable for joblib to unpickle the model
        sys.path.insert(0, str(wq_dir))
        import ordinal_classifier  # noqa: F401
        import wqi_regressor  # noqa: F401

        artifacts = wq_dir / "artifacts_no_site"
        models = wq_dir / "models_no_site"

        recommended = json.loads((artifacts / "recommended_model.json").read_text())
        self.name = recommended["model_name"]
        self.macro_f1 = recommended.get("macro_f1")

        files = {
            "Random Forest": "random_forest.pkl",
            "XGBoost": "xgboost_model.pkl",
            "LightGBM": "lgbm_model.pkl",
            "Ordinal LR (sklearn-cumulative-link)": "ordinal_lr.pkl",
            "Subsampled RBF SVM": "rbf_svm.pkl",
            "WQI Spline-GAM": "wqi_gam_full.pkl",
        }
        fname = recommended.get("model_file") or files.get(self.name)
        if not fname:
            raise ValueError(f"unknown model '{self.name}' — add it to Model._load")

        self.model = joblib.load(models / fname)
        self.wq_dir = wq_dir
        self.scaler = joblib.load(artifacts / "scaler.pkl")
        enc = json.loads((artifacts / "label_encodings.json").read_text())
        self.inv_enc = enc["status_inverse"]
        self.feature_order = enc["feature_order"]
        self.training_range = enc["training_range"]
        print(f"  Model: {self.name}  (macro F1 {self.macro_f1})")

    def predict(self, values, allow_unseen=False):
        """values: dict with DO, pH, ORP, Cond, Temp. Returns a result dict.

        allow_unseen=True (the "Test the model" panel only) still answers for
        values outside the training data, and lists them under "unseen" so the
        page can mark the answer as unreliable. The live reading never does."""
        if not self.ok:
            return {"ok": False, "reason": "Model is not loaded"}

        missing = [k for k in self.feature_order if values.get(k) is None]
        if missing:
            return {"ok": False, "reason": f"Waiting for {', '.join(missing)}"}

        for key in self.feature_order:
            lo, hi = BOUNDS[key]
            v = float(values[key])
            if not (lo <= v <= hi):
                return {"ok": False, "reason": f"{key} is {v:g}, outside {lo:g} to {hi:g}"}

        # The model knows nothing about values it never saw, and will still
        # answer confidently (DO 0.1 came out "Excellent"). Give no class.
        unseen = []
        for key in self.feature_order:
            lo, hi = self.training_range[key]
            v = float(values[key])
            if not (lo <= v <= hi):
                unseen.append(f"{key} {v:g} (seen {lo:g} to {hi:g})")
        if unseen and not allow_unseen:
            return {"ok": False,
                    "reason": f"Cannot judge: outside the training data: {', '.join(unseen)}"}

        import numpy as np

        row = np.array([[float(values[k]) for k in self.feature_order]], dtype=float)
        scaled = self.scaler.transform(row)
        code = int(self.model.predict(scaled)[0])
        label = self.inv_enc[str(code)]

        probs = {}
        if hasattr(self.model, "predict_proba"):
            p = self.model.predict_proba(scaled)[0]
            probs = {
                self.inv_enc[c]: round(float(p[int(c)]), 4)
                for c in sorted(self.inv_enc.keys(), key=int)
                if int(c) < len(p)
            }

        out = {
            "ok": True, "status": label, "code": code, "probabilities": probs,
            "contributions": self._contributions(scaled, code),
        }
        if hasattr(self.model, "predict_wqi"):
            out["wqi"] = round(float(self.model.predict_wqi(scaled)[0]), 1)
        if unseen:
            out["unseen"] = unseen
        return out

    def _contributions(self, scaled, code):
        if hasattr(self.model, "contributions"):
            return self._wqi_contributions(scaled)
        return self._ordinal_contributions(scaled, code)

    def _wqi_contributions(self, scaled):
        """WQI Spline-GAM: the estimate is a typical reading's WQI plus one
        curve per sensor, so each bar is that sensor's exact share of the
        estimate (in WQI points; higher WQI = more polluted)."""
        try:
            push = self.model.contributions(scaled)[0]
            parts = [{"feature": f, "push": round(float(p), 2)}
                     for f, p in zip(self.feature_order, push)]
            parts.sort(key=lambda d: abs(d["push"]), reverse=True)
            wqi = float(self.model.predict_wqi(scaled)[0])
            return {
                "title": f"Estimated WQI {wqi:.1f} = typical reading "
                         f"{self.model.base_wqi_:.1f}, plus each sensor's push:",
                "better": "lower WQI (cleaner)",
                "worse": "higher WQI (more polluted)",
                "note": "The model adds up one smooth curve per sensor, so these bars sum "
                        "exactly to the estimate. Bands: under 10 Excellent, 10-20 Good, "
                        "20-30 Fair, 30-40 Poor, 40+ Very Poor.",
                "parts": parts,
            }
        except Exception:
            return None

    def _ordinal_contributions(self, scaled, code):
        """Why this class and not a neighbouring one.

        Ordinal LR is a stack of K-1 linear classifiers, each asking "is the
        class worse than k?". Because each one is linear, its decision is
        literally a weighted sum, so an input's push is exactly
        weight x scaled_value. This is the real arithmetic the model did, not
        an attribution heuristic bolted on afterwards.

        We report the boundary separating the predicted class from the next
        worse one, since that is the decision that actually picked it.
        """
        try:
            clfs = getattr(self.model, "classifiers_", None)
            if not clfs:
                return None
            k = min(int(code), len(clfs) - 1)
            coef = clfs[k].coef_[0]
            parts = [
                {"feature": f, "push": round(float(coef[i] * scaled[0][i]), 4)}
                for i, f in enumerate(self.feature_order)
            ]
            parts.sort(key=lambda d: abs(d["push"]), reverse=True)
            return {
                "better": self.inv_enc.get(str(k), "better"),
                "worse": self.inv_enc.get(str(k + 1), "worse"),
                "parts": parts,
            }
        except Exception:
            return None


MODEL = Model(CFG["wq_ml_dir"])


# --------------------------------------------------------------------------
# Reading the ESP32
# --------------------------------------------------------------------------
def _f(v):
    """Parse a number that may be blank, None, or the string 'nan'."""
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        f = float(s)
        return None if math.isnan(f) else f
    except ValueError:
        return None


class HttpSource:
    """Reads the ESP32's /data endpoint over Wi-Fi."""

    kind = "wifi"

    def __init__(self, url):
        self.url = url.rstrip("/")
        self.label = self.url

    def read(self):
        r = requests.get(f"{self.url}/data", timeout=3)
        r.raise_for_status()
        d = r.json()
        return {
            "ph": _f(d.get("ph")),
            "ph_volt": _f(d.get("phv")),
            "temp": _f(d.get("temp")),
            "tds": _f(d.get("tds")),
            "ec": _f(d.get("ec")),
            "level": _f(d.get("level")),
            "wet": bool(d.get("wet")),
            "stable": bool(d.get("stable")),
        }


class SerialSource:
    """Reads the CSV lines the ESP32 prints over USB, which look like:
         pH,pH_volt,Temp_C,TDS_ppm,EC_uS_cm,Level_pct,Level_mV,stable
         10.38,3.512,31.60,93,186,11,162,no
    """

    kind = "usb"

    def __init__(self, port, baud, wet_mv):
        import serial

        self.port = port
        self.wet_mv = wet_mv
        self.ser = serial.Serial(port, baud, timeout=2)
        self.label = port

    def read(self):
        deadline = time.time() + 6
        while time.time() < deadline:
            line = self.ser.readline().decode("utf-8", "replace").strip()
            parsed = self._parse(line, self.wet_mv)
            if parsed:
                return parsed
        raise TimeoutError("no sensor line from the serial port in 6 s")

    @staticmethod
    def _parse(line, wet_mv):
        parts = line.split(",")
        if len(parts) != 8:
            return None
        if parts[0].lower().startswith("ph"):  # the header line
            return None
        ph, phv, temp, tds, ec, level, mv, stable = parts
        level_mv = _f(mv)
        if level_mv is None:
            return None
        return {
            "ph": _f(ph),
            "ph_volt": _f(phv),
            "temp": _f(temp),
            "tds": _f(tds),
            "ec": _f(ec),
            "level": _f(level),
            "wet": level_mv > wet_mv,
            "stable": stable.strip().lower() == "yes",
        }


class DemoSource:
    """Fake readings so the dashboard can be used with no hardware attached."""

    kind = "demo"
    label = "demo mode (no hardware)"

    def __init__(self):
        self.t = 0

    def read(self):
        self.t += 1
        drift = math.sin(self.t / 30.0)
        ec = 180 + drift * 40 + random.uniform(-4, 4)
        return {
            "ph": round(7.4 + drift * 0.5 + random.uniform(-0.03, 0.03), 2),
            "ph_volt": round(2.5 + drift * 0.1, 3),
            "temp": round(27.5 + drift * 2 + random.uniform(-0.1, 0.1), 1),
            "tds": round(ec * 0.5),
            "ec": round(ec),
            "level": round(58 + drift * 12),
            "wet": True,
            "stable": self.t > 10,
        }


def find_source(cfg, demo=False):
    """Try, in order: the configured URL, the board's hotspot, then USB."""
    if demo:
        return DemoSource()

    urls = [u for u in (cfg.get("esp32_url", "").strip(), "http://192.168.4.1") if u]
    for url in urls:
        try:
            src = HttpSource(url)
            src.read()
            print(f"  ESP32 found over Wi-Fi at {url}")
            return src
        except Exception:
            pass

    try:
        from serial.tools import list_ports
    except ImportError:
        return None

    wanted = cfg.get("serial_port", "auto")
    ports = [p.device for p in list_ports.comports()]
    if wanted and wanted != "auto":
        ports = [wanted]

    for port in ports:
        try:
            src = SerialSource(port, cfg["serial_baud"], cfg["level_wet_mv"])
            src.read()
            print(f"  ESP32 found over USB on {port}")
            return src
        except Exception:
            continue

    return None


# --------------------------------------------------------------------------
# Shared state
# --------------------------------------------------------------------------
class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = {}
        self.history = deque(maxlen=150)  # ~5 minutes at 2 s
        self.last_read_at = None
        self.source_label = None
        self.source_kind = None
        self.do = None
        self.orp = None
        self.prediction = {"ok": False, "reason": "Waiting for a reading"}
        self.blynk_ok = None
        self.blynk_error = None
        self.last_push_at = None
        self.sample_count = self._count_rows()

    @staticmethod
    def _count_rows():
        if not LOG_PATH.exists():
            return 0
        with LOG_PATH.open() as f:
            return max(sum(1 for _ in f) - 1, 0)

    def snapshot(self):
        with self.lock:
            stale = (
                self.last_read_at is None
                or (time.time() - self.last_read_at) > CFG["poll_interval_s"] * 4
            )
            return {
                "latest": dict(self.latest),
                "history": list(self.history),
                "connected": not stale,
                "source": self.source_label,
                "source_kind": self.source_kind,
                "last_read_ago_s": (
                    None if self.last_read_at is None else round(time.time() - self.last_read_at, 1)
                ),
                "do": self.do,
                "orp": self.orp,
                "prediction": dict(self.prediction),
                "blynk_ok": self.blynk_ok,
                "blynk_error": self.blynk_error,
                "last_push_ago_s": (
                    None if self.last_push_at is None else round(time.time() - self.last_push_at, 1)
                ),
                "sample_count": self.sample_count,
                "model_name": MODEL.name,
                "model_ok": MODEL.ok,
                "model_error": MODEL.error,
                "model_path": str(MODEL.tried_path) if MODEL.tried_path else None,
                "model_searched": list(getattr(MODEL, "searched", [])),
                "model_macro_f1": getattr(MODEL, "macro_f1", None),
                "training_range": MODEL.training_range,
                # Identity of the process actually answering. If this doesn't
                # match the terminal you just started, you're looking at a
                # stale server — the page is served fresh from disk, but the
                # Python code is whatever was loaded at startup.
                "pid": os.getpid(),
                "started_at": START_TIME,
                "uptime_s": round(time.time() - START_TIME),
                "poll_interval_s": CFG["poll_interval_s"],
                "push_interval_s": CFG["push_interval_s"],
            }

    def recompute_prediction(self):
        """Caller must hold the lock."""
        r = self.latest
        self.prediction = MODEL.predict(
            {
                "DO": self.do,
                "pH": r.get("ph"),
                "ORP": self.orp,
                "Cond": r.get("ec"),
                "Temp": r.get("temp"),
            }
        )


STATE = State()


# --------------------------------------------------------------------------
# Blynk
# --------------------------------------------------------------------------
def _blynk_call(params):
    """One request to Blynk. Returns (ok, error_text_or_None)."""
    try:
        r = requests.get(
            f"{CFG['blynk_server'].rstrip('/')}/external/api/update",
            params=params,
            timeout=8,
        )
        if r.status_code == 200:
            return True, None
        return False, f"Blynk replied {r.status_code}: {r.text[:120]}"
    except Exception as e:
        return False, f"Could not reach Blynk: {e}"


def blynk_push(values):
    """values: {'v0': 7.8, 'v6': 'Fair', ...}

    Numbers go up together in one shorthand request (?v0=1&v1=2), which is
    cheap and works fine for them.

    TEXT pins are sent ONE AT A TIME using the explicit form
    (?pin=V6&value=Fair). The shorthand form does not reliably carry string
    datastreams — numeric pins in the same request land while the text pin is
    silently dropped, with the response still coming back 200. That is why the
    predicted status never appeared on the dashboard while DO and ORP did.
    """
    token = CFG.get("blynk_token", "").strip()
    if not token:
        with STATE.lock:
            STATE.blynk_ok = False
            STATE.blynk_error = "No Blynk token in config.json"
        return

    numbers, texts = {}, {}
    for k, v in values.items():
        if v is None:
            continue
        (texts if isinstance(v, str) else numbers)[k] = v

    ok, err = True, None

    if numbers:
        good, e = _blynk_call({"token": token, **numbers})
        ok &= good
        err = err or e

    for pin, val in texts.items():
        good, e = _blynk_call({"token": token, "pin": pin.upper(), "value": val})
        ok &= good
        err = err or e

    with STATE.lock:
        STATE.blynk_ok = ok
        STATE.blynk_error = err
        if ok:
            STATE.last_push_at = time.time()


def sensor_pins():
    with STATE.lock:
        r = dict(STATE.latest)
    if not r:
        return {}
    out = {}
    for key, pin in (("ph", "v0"), ("temp", "v1"), ("ec", "v2"), ("level", "v3"), ("tds", "v7")):
        if r.get(key) is not None:
            out[pin] = r[key]
    out["v8"] = "WET" if r.get("wet") else "DRY"
    return out


def manual_pins():
    with STATE.lock:
        do, orp, pred = STATE.do, STATE.orp, dict(STATE.prediction)
    out = {}
    if do is not None:
        out["v4"] = do
    if orp is not None:
        out["v5"] = orp
    # Plain ASCII only. An em-dash here has to survive URL encoding on the way
    # to Blynk and the widget's own rendering, and it buys nothing over a word
    # that says what is actually happening.
    out["v6"] = pred.get("status") if pred.get("ok") else "no prediction"
    return out


# --------------------------------------------------------------------------
# Background threads
# --------------------------------------------------------------------------
def poller(demo):
    source = None
    while True:
        if source is None:
            source = find_source(CFG, demo)
            if source is None:
                with STATE.lock:
                    STATE.source_label = None
                    STATE.source_kind = None
                time.sleep(3)
                continue
            with STATE.lock:
                STATE.source_label = source.label
                STATE.source_kind = source.kind
        try:
            reading = source.read()
            with STATE.lock:
                STATE.latest = reading
                STATE.last_read_at = time.time()
                STATE.history.append({"t": round(time.time(), 1), **reading})
                STATE.recompute_prediction()
        except Exception as e:
            print(f"  lost the ESP32 ({e}); looking for it again")
            source = None
        time.sleep(CFG["poll_interval_s"])


def pusher():
    """Sensors go up on a slow timer to protect the Blynk message quota.
    DO, ORP and the prediction go up immediately whenever they change, since
    those are the ones you're actively waiting to see."""
    last_manual = None
    last_sensor_push = 0.0
    while True:
        now = time.time()
        manual = manual_pins()

        if manual != last_manual:
            blynk_push(manual)
            last_manual = manual

        if now - last_sensor_push >= CFG["push_interval_s"]:
            pins = sensor_pins()
            if pins:
                blynk_push(pins)
            last_sensor_push = now

        time.sleep(1)


# --------------------------------------------------------------------------
# Web app
# --------------------------------------------------------------------------
app = Flask(__name__, static_folder=None)

CSV_HEADER = [
    "timestamp", "sample_id", "site", "notes",
    "DO_mg_L", "pH", "ORP_V", "Cond_uS_cm", "Temp_C",
    "TDS_ppm", "Level_pct", "probe_state", "pH_volt", "stable",
    "predicted_status", "model",
]


@app.route("/")
def index():
    return send_from_directory(THIS_DIR, "dashboard.html")


@app.route("/api/state")
def api_state():
    return jsonify(STATE.snapshot())


@app.route("/api/benchmark")
def api_benchmark():
    """The model comparison written by 11_benchmark.py, for the table at the
    bottom of the dashboard."""
    wq_dir = getattr(MODEL, "wq_dir", None) or MODEL.tried_path
    path = Path(wq_dir) / "reports" / "benchmark.json" if wq_dir else None
    if not path or not path.exists():
        return jsonify({"models": []})
    return Response(path.read_text(), mimetype="application/json")


@app.route("/api/inputs", methods=["POST"])
def api_inputs():
    body = request.get_json(force=True, silent=True) or {}
    errors = {}

    for key, field, label in (("do", "DO", "DO"), ("orp", "ORP", "ORP")):
        if key not in body:
            continue
        raw = body[key]
        if raw is None or str(raw).strip() == "":
            with STATE.lock:
                setattr(STATE, key, None)
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            errors[key] = f"{label} must be a number"
            continue
        lo, hi = BOUNDS[field]
        if not (lo <= v <= hi):
            errors[key] = f"{label} must be between {lo:g} and {hi:g}"
            continue
        with STATE.lock:
            setattr(STATE, key, v)

    with STATE.lock:
        STATE.recompute_prediction()

    threading.Thread(target=lambda: blynk_push(manual_pins()), daemon=True).start()
    return jsonify({"errors": errors, **STATE.snapshot()})


@app.route("/api/try", methods=["POST"])
def api_try():
    """The "Test the model" panel: predict for five typed values.

    Deliberately separate from /api/inputs: it reads and changes nothing else,
    so the live reading, Blynk and samples.csv are never touched by a test."""
    body = request.get_json(force=True, silent=True) or {}
    values, errors = {}, {}
    for key in MODEL.feature_order:
        raw = body.get(key)
        if raw is None or str(raw).strip() == "":
            errors[key] = "Required"
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            errors[key] = "Must be a number"
            continue
        lo, hi = BOUNDS[key]
        if not (lo <= v <= hi):  # also rejects nan / inf
            errors[key] = f"Must be between {lo:g} and {hi:g}"
            continue
        values[key] = v
    if errors:
        return jsonify({"errors": errors, "prediction": None}), 400
    return jsonify({"errors": {}, "values": values,
                    "prediction": MODEL.predict(values, allow_unseen=True)})


@app.route("/api/sample", methods=["POST"])
def api_sample():
    body = request.get_json(force=True, silent=True) or {}
    sample_id = str(body.get("sample_id", "")).strip()
    if not sample_id:
        return jsonify({"error": "Give the sample an ID first"}), 400

    snap = STATE.snapshot()
    r = snap["latest"]
    if not r:
        return jsonify({"error": "No reading from the probe yet"}), 400

    pred = snap["prediction"]
    row = [
        datetime.now().isoformat(timespec="seconds"),
        sample_id,
        str(body.get("site", "")).strip(),
        str(body.get("notes", "")).strip().replace("\n", " "),
        snap["do"], r.get("ph"), snap["orp"], r.get("ec"), r.get("temp"),
        r.get("tds"), r.get("level"),
        "WET" if r.get("wet") else "DRY",
        r.get("ph_volt"),
        "yes" if r.get("stable") else "no",
        pred.get("status") if pred.get("ok") else "",
        MODEL.name or "",
    ]

    new_file = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(CSV_HEADER)
        w.writerow(row)

    with STATE.lock:
        STATE.sample_count += 1
        count = STATE.sample_count

    warning = None
    if not r.get("stable"):
        warning = "Saved, but the pH reading had not settled yet"
    return jsonify({"saved": sample_id, "count": count, "warning": warning})


@app.route("/api/samples")
def api_samples():
    """Every saved sample, newest first, for the comparison table."""
    if not LOG_PATH.exists():
        return jsonify({"columns": CSV_HEADER, "rows": []})
    with LOG_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows.reverse()
    return jsonify({"columns": CSV_HEADER, "rows": rows})


@app.route("/api/log.csv")
def api_log():
    if not LOG_PATH.exists():
        return Response("No samples saved yet\n", mimetype="text/plain", status=404)
    return Response(
        LOG_PATH.read_text(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=river_samples.csv"},
    )


def main():
    ap = argparse.ArgumentParser(description="River Monitor ground station")
    ap.add_argument("--demo", action="store_true",
                    help="run with fake readings, no hardware needed")
    ap.add_argument("--port", type=int, default=None, help="web server port")
    args = ap.parse_args()

    port = args.port or CFG["http_port"]

    print("\n=== River Monitor ground station ===")
    if args.demo:
        print("  DEMO MODE — readings are fake")
    if not CFG.get("blynk_token", "").strip():
        print("  No Blynk token in config.json — nothing will be sent to Blynk.")

    threading.Thread(target=poller, args=(args.demo,), daemon=True).start()
    threading.Thread(target=pusher, daemon=True).start()

    # Windows will happily let a second process bind a port that is already
    # being served, and then the browser talks to whichever one it likes —
    # usually the old one. That looks exactly like "my code changes did
    # nothing", so refuse to start quietly into that mess.
    busy = False
    try:
        probe = socket.create_connection(("127.0.0.1", port), timeout=0.7)
        probe.close()
        busy = True
    except OSError:
        pass

    if busy:
        print("\n" + "!" * 68)
        print(f"  Port {port} is ALREADY serving — another River Station is running.")
        print("  Your browser would keep talking to the OLD one, which still has")
        print("  the old Python code in memory, so nothing you changed would show.")
        print("\n  Close the other terminal (Ctrl+C there), or find and stop it:")
        print(f"      netstat -ano | findstr :{port}        (Windows)")
        print( "      taskkill /F /PID <the number at the end>")
        print(f"\n  Or start this one on a free port:  python river_station.py --port {port + 1}")
        print("!" * 68 + "\n")
        sys.exit(1)

    print(f"\n  Dashboard: http://localhost:{port}")
    print(f"  (this process is pid {os.getpid()} — the page shows it too)\n")
    app.run(host="0.0.0.0", port=port, threaded=True)


if __name__ == "__main__":
    main()
