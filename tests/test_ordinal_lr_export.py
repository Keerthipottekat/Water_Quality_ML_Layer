"""
tests/test_ordinal_lr_export.py -- Verification tests for Step 8 JSON export
============================================================================
Verifies:
  1. ordinal_lr_inference.py uses neither joblib nor pickle.
  2. models/ordinal_lr.json exactly matches models_no_site/ordinal_lr.pkl,
     artifacts_no_site/scaler.pkl, and artifacts_no_site/label_encodings.json.
  3. Predictions and probabilities from the JSON predictor match the original
     saved checkpoint on >= 100 held-out test samples covering all five classes
     (exact class match, probability tolerance < 1e-6).
  4. Inference depends only on the five sensors (DO, pH, ORP, Cond, Temp).
  5. Missing, invalid, non-finite, and out-of-range inputs are rejected cleanly.
"""
import ast
import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ordinal_classifier import CumulativeLinkOrdinalClassifier  # noqa: F401
import ordinal_lr_inference as oli


class TestOrdinalLRExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.json_path = ROOT / "models" / "ordinal_lr.json"
        cls.pkl_path = ROOT / "models_no_site" / "ordinal_lr.pkl"
        cls.scaler_path = ROOT / "artifacts_no_site" / "scaler.pkl"
        cls.enc_path = ROOT / "artifacts_no_site" / "label_encodings.json"

        cls.payload = json.loads(cls.json_path.read_text(encoding="utf-8"))
        cls.orig_model = joblib.load(cls.pkl_path)
        cls.orig_scaler = joblib.load(cls.scaler_path)
        cls.orig_enc = json.loads(cls.enc_path.read_text(encoding="utf-8"))
        cls.predictor = oli.OrdinalLRPredictor.from_json(cls.json_path)

        cls.X_test_df = pd.read_parquet(ROOT / "data_no_site" / "X_test.parquet")
        cls.y_test = pd.read_parquet(ROOT / "data_no_site" / "y_test.parquet")["Status_enc"].values

    def test_inference_module_has_no_joblib_or_pickle(self):
        source = (ROOT / "ordinal_lr_inference.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("joblib", imported)
        self.assertNotIn("pickle", imported)

    def test_exported_parameters_match_checkpoint_and_metadata(self):
        expected_order = ["DO", "pH", "ORP", "Cond", "Temp"]
        self.assertEqual(self.payload["feature_order"], expected_order)
        self.assertEqual(self.orig_enc["feature_order"], expected_order)

        expected_labels = ["Excellent", "Good", "Fair", "Poor", "Very Poor"]
        self.assertEqual(self.payload["class_labels"], expected_labels)
        self.assertEqual(self.payload["classes"], [0, 1, 2, 3, 4])

        np.testing.assert_allclose(self.payload["scaler"]["mean"], self.orig_scaler.mean_, rtol=0, atol=1e-12)
        np.testing.assert_allclose(self.payload["scaler"]["scale"], self.orig_scaler.scale_, rtol=0, atol=1e-12)

        self.assertEqual(len(self.payload["ordinal_thresholds"]), 4)
        for idx, (thr, clf) in enumerate(zip(self.payload["ordinal_thresholds"], self.orig_model.classifiers_)):
            self.assertEqual(thr["index"], idx)
            self.assertEqual(thr["threshold_class_code"], idx)
            np.testing.assert_allclose(thr["coef"], clf.coef_[0], rtol=0, atol=1e-12)
            self.assertAlmostEqual(thr["intercept"], float(clf.intercept_[0]), places=12)

    def test_held_out_test_agreement_across_all_five_classes(self):
        # Sample up to 60 rows per class across all 5 classes (300 held-out test samples >= 100).
        rng = np.random.default_rng(42)
        selected = []
        for cls_code in range(5):
            cls_idx = np.where(self.y_test == cls_code)[0]
            self.assertGreaterEqual(len(cls_idx), 60, f"Class {cls_code} has too few test rows")
            chosen = rng.choice(cls_idx, size=60, replace=False)
            selected.extend(chosen.tolist())
        selected = np.array(selected, dtype=int)
        self.assertGreaterEqual(len(selected), 100)

        X_scaled = self.X_test_df[self.payload["feature_order"]].values[selected]
        X_raw = self.orig_scaler.inverse_transform(X_scaled)

        orig_preds = self.orig_model.predict(X_scaled)
        orig_probs = self.orig_model.predict_proba(X_scaled)

        # Confirm our held-out sample actually triggers all 5 predicted classes as well.
        self.assertEqual(set(int(c) for c in orig_preds), {0, 1, 2, 3, 4})

        max_prob_diff = 0.0
        feature_order = self.payload["feature_order"]
        for i, raw_row in enumerate(X_raw):
            reading = {name: float(val) for name, val in zip(feature_order, raw_row)}
            out = self.predictor.predict(reading)
            self.assertEqual(out["code"], int(orig_preds[i]))
            self.assertEqual(out["status"], self.payload["index_to_class"][str(int(orig_preds[i]))])
            prob_diff = float(np.max(np.abs(np.array(out["probabilities_vector"]) - orig_probs[i])))
            max_prob_diff = max(max_prob_diff, prob_diff)
            self.assertLess(prob_diff, 1e-6)

        self.assertLess(max_prob_diff, 1e-6)

    def test_no_site_dependency(self):
        base = {"DO": 8.5, "pH": 7.8, "ORP": 0.12, "Cond": 450.0, "Temp": 25.0}
        res_plain = self.predictor.predict(base)
        # Even if Site/Site_enc are absent (or present as extraneous keys), output depends only on the 5 sensors.
        res_with_extra = self.predictor.predict({**base, "Site": "Sangam", "Site_enc": 999})
        self.assertEqual(res_plain["code"], res_with_extra["code"])
        self.assertEqual(res_plain["probabilities_vector"], res_with_extra["probabilities_vector"])

    def test_invalid_and_missing_inputs(self):
        valid = {"DO": 8.5, "pH": 7.8, "ORP": 0.12, "Cond": 450.0, "Temp": 25.0}

        # Missing each required sensor
        for key in ("DO", "pH", "ORP", "Cond", "Temp"):
            incomplete = {k: v for k, v in valid.items() if k != key}
            with self.assertRaises(ValueError):
                self.predictor.predict(incomplete)

        # Invalid types, NaN, Inf, and out-of-range values
        bad_cases = [
            {**valid, "DO": None},
            {**valid, "pH": "bad"},
            {**valid, "ORP": True},
            {**valid, "Cond": float("nan")},
            {**valid, "Temp": float("inf")},
            {**valid, "DO": -0.1},
            {**valid, "pH": 14.5},
            {**valid, "ORP": 2.5},
            {**valid, "Cond": -10.0},
            {**valid, "Temp": 120.0},
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                self.predictor.predict(bad)

        with self.assertRaises(TypeError):
            self.predictor.predict([8.5, 7.8, 0.12, 450.0, 25.0])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main(verbosity=2)
