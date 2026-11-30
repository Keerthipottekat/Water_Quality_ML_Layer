"""
ordinal_lr_inference.py -- Pure-Python inference for exported Ordinal LR JSON
=============================================================================
Loads models/ordinal_lr.json directly without joblib or pickle and reproduces
StandardScaler + CumulativeLinkOrdinalClassifier (Frank & Hall, 2001) using
only the five sensor inputs: DO, pH, ORP, Cond, Temp.
"""
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Union

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "ordinal_lr.json"

PHYSICAL_BOUNDS: Dict[str, tuple] = {
    "DO": (0.0, 20.0),
    "pH": (0.0, 14.0),
    "ORP": (-1.999, 1.999),
    "Cond": (0.0, 10000.0),
    "Temp": (0.0, 100.0),
}


def _sigmoid(z: float) -> float:
    """Overflow-safe logistic sigmoid 1 / (1 + exp(-z))."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _as_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Sensor '{name}' must be a finite number, got {value!r}.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Sensor '{name}' must be a finite number, got {value!r}.") from exc
    if not math.isfinite(num):
        raise ValueError(f"Sensor '{name}' must be finite, got {value!r}.")
    return num


class OrdinalLRPredictor:
    """Five-sensor cumulative-link ordinal logistic regression loaded from JSON."""

    def __init__(self, payload: Mapping[str, object]):
        self.model_name = str(payload["model_name"])
        self.feature_order: List[str] = list(payload["feature_order"])
        scaler = payload["scaler"]
        self.mean: List[float] = [float(v) for v in scaler["mean"]]
        self.scale: List[float] = [float(v) for v in scaler["scale"]]
        self.classes: List[int] = [int(c) for c in payload["classes"]]
        self.class_labels: List[str] = [str(lbl) for lbl in payload["class_labels"]]
        self.index_to_class: Dict[int, str] = {
            int(k): str(v) for k, v in payload["index_to_class"].items()
        }
        self.training_range: Dict[str, Sequence[float]] = dict(payload.get("training_range", {}))

        thresholds = sorted(payload["ordinal_thresholds"], key=lambda t: int(t["index"]))
        self.thresholds = [
            {
                "index": int(t["index"]),
                "threshold_class_code": int(t["threshold_class_code"]),
                "threshold_class_label": str(t["threshold_class_label"]),
                "coef": [float(c) for c in t["coef"]],
                "intercept": float(t["intercept"]),
            }
            for t in thresholds
        ]
        self._validate_schema()

    def _validate_schema(self) -> None:
        n_feat = len(self.feature_order)
        if n_feat == 0:
            raise ValueError("Invalid model JSON: 'feature_order' is empty.")
        if len(self.mean) != n_feat or len(self.scale) != n_feat:
            raise ValueError("Invalid model JSON: scaler length does not match 'feature_order'.")
        if any(s == 0.0 or not math.isfinite(s) for s in self.scale):
            raise ValueError("Invalid model JSON: scaler 'scale' contains zero or non-finite values.")
        n_classes = len(self.classes)
        if n_classes < 2 or len(self.class_labels) != n_classes:
            raise ValueError("Invalid model JSON: inconsistent class definitions.")
        if len(self.thresholds) != n_classes - 1:
            raise ValueError(
                f"Invalid model JSON: expected {n_classes - 1} thresholds, got {len(self.thresholds)}."
            )
        for t in self.thresholds:
            if len(t["coef"]) != n_feat:
                raise ValueError("Invalid model JSON: threshold coefficient length mismatch.")

    @classmethod
    def from_json(cls, path: Union[str, Path] = DEFAULT_MODEL_PATH) -> "OrdinalLRPredictor":
        model_path = Path(path)
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        return cls(payload)

    def extract_features(
        self,
        reading: Mapping[str, object],
        check_bounds: bool = True,
    ) -> List[float]:
        """Validate and order the 5 raw sensor values according to feature_order."""
        if not isinstance(reading, Mapping):
            raise TypeError(f"Expected a mapping of sensor readings, got {type(reading).__name__}.")

        missing = [name for name in self.feature_order if name not in reading]
        if missing:
            raise ValueError(f"Missing required sensor field(s): {', '.join(missing)}.")

        values: List[float] = []
        for name in self.feature_order:
            val = _as_finite_float(name, reading[name])
            if check_bounds and name in PHYSICAL_BOUNDS:
                lo, hi = PHYSICAL_BOUNDS[name]
                if not (lo <= val <= hi):
                    raise ValueError(
                        f"Sensor '{name}'={val} is outside valid physical range [{lo}, {hi}]."
                    )
            values.append(val)
        return values

    def scale_features(self, raw_values: Sequence[float]) -> List[float]:
        """Apply StandardScaler transformation: (x - mean) / scale."""
        if len(raw_values) != len(self.feature_order):
            raise ValueError(
                f"Expected {len(self.feature_order)} features, got {len(raw_values)}."
            )
        return [(x - m) / s for x, m, s in zip(raw_values, self.mean, self.scale)]

    def predict_proba_from_scaled(self, scaled_values: Sequence[float]) -> List[float]:
        """Compute ordered class probabilities from an already-scaled feature vector."""
        if len(scaled_values) != len(self.feature_order):
            raise ValueError(
                f"Expected {len(self.feature_order)} scaled features, got {len(scaled_values)}."
            )

        # Cumulative probabilities P(y > k) for k = 0 .. K-2
        cumprobs = []
        for t in self.thresholds:
            z = sum(w * x for w, x in zip(t["coef"], scaled_values)) + t["intercept"]
            cumprobs.append(_sigmoid(z))

        n_classes = len(self.classes)
        probs = [0.0] * n_classes
        probs[0] = 1.0 - cumprobs[0]
        for k in range(1, n_classes - 1):
            probs[k] = cumprobs[k - 1] - cumprobs[k]
        probs[n_classes - 1] = cumprobs[n_classes - 2]

        # Match CumulativeLinkOrdinalClassifier clipping and row normalization.
        probs = [min(max(p, 0.0), 1.0) for p in probs]
        total = sum(probs)
        if total != 0.0:
            probs = [p / total for p in probs]
        return probs

    def predict_proba_vector(
        self,
        reading: Mapping[str, object],
        check_bounds: bool = True,
    ) -> List[float]:
        raw_values = self.extract_features(reading, check_bounds=check_bounds)
        scaled_values = self.scale_features(raw_values)
        return self.predict_proba_from_scaled(scaled_values)

    def predict_proba(
        self,
        reading: Mapping[str, object],
        check_bounds: bool = True,
    ) -> Dict[str, float]:
        probs = self.predict_proba_vector(reading, check_bounds=check_bounds)
        return {label: prob for label, prob in zip(self.class_labels, probs)}

    def predict(
        self,
        reading: Mapping[str, object],
        check_bounds: bool = True,
    ) -> Dict[str, object]:
        """Predict water-quality class and probabilities from a 5-sensor reading."""
        raw_values = self.extract_features(reading, check_bounds=check_bounds)
        scaled_values = self.scale_features(raw_values)
        probs = self.predict_proba_from_scaled(scaled_values)

        best_idx = max(range(len(probs)), key=probs.__getitem__)
        pred_code = self.classes[best_idx]
        pred_label = self.index_to_class[pred_code]

        outside_range = []
        for name, val in zip(self.feature_order, raw_values):
            bounds = self.training_range.get(name)
            if bounds and not (bounds[0] <= val <= bounds[1]):
                outside_range.append(f"{name}={val:g} (seen {bounds[0]:g}..{bounds[1]:g})")

        return {
            "status": pred_label,
            "code": pred_code,
            "probabilities": {lbl: p for lbl, p in zip(self.class_labels, probs)},
            "probabilities_vector": probs,
            "outside_training_range": outside_range,
        }

    def predict_batch(
        self,
        readings: Iterable[Mapping[str, object]],
        check_bounds: bool = True,
    ) -> List[Dict[str, object]]:
        return [self.predict(r, check_bounds=check_bounds) for r in readings]


def load_model(path: Union[str, Path] = DEFAULT_MODEL_PATH) -> OrdinalLRPredictor:
    return OrdinalLRPredictor.from_json(path)


def predict_reading(
    reading: Mapping[str, object],
    model_path: Optional[Union[str, Path]] = None,
    check_bounds: bool = True,
) -> Dict[str, object]:
    predictor = load_model(model_path or DEFAULT_MODEL_PATH)
    return predictor.predict(reading, check_bounds=check_bounds)
