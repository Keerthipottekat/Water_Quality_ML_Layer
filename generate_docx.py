"""
generate_docx.py -- model descriptions document
===============================================
Writes Water_Quality_Model_Descriptions.docx. Every score is read from
reports/benchmark.json (written by 11_benchmark.py) -- the old version had
scores typed in by hand that did not match any run of the models.

Usage:
  python generate_docx.py
"""
import json
from datetime import datetime
from pathlib import Path

import docx

ROOT = Path(__file__).parent

DESCRIPTIONS = {
    "Random Forest": "An ensemble of 500 decision trees, each trained on a random resample of the rows; "
                     "the trees vote on the class.",
    "XGBoost": "Gradient-boosted decision trees: each new tree corrects the errors of the trees before it. "
               "Stopped early on the validation days.",
    "LightGBM": "Gradient boosting like XGBoost, but growing trees leaf-wise, which makes it very fast. "
                "Stopped early on the validation days.",
    "Ordinal LR (sklearn-cumulative-link)": "Ordinal logistic regression: four linear yes/no models, one per "
                                            "boundary (\"is the water worse than Good?\" and so on), which keeps "
                                            "the classes in order.",
    "Subsampled RBF SVM": "A support vector machine with a radial-basis kernel. Its training cost grows very fast "
                          "with data size, so it is trained on a 10,000-row stratified sample.",
    "Keras MLP": "A feed-forward neural network: three hidden layers (128, 64, 32 units, ReLU, dropout 0.3).",
    "Plain LSTM": "A two-layer LSTM reading the last 10 minutes of readings, with the site as a static input.",
    "Adaptive Bi-GRU": "A bidirectional GRU over the last 10 minutes with Bahdanau attention choosing which "
                       "minutes matter.",
    "Adaptive Bi-LSTM": "A bidirectional LSTM over the last 10 minutes with Bahdanau attention.",
    "TFT (Temporal Fusion Transformer)": "A compact Temporal Fusion Transformer: variable selection over the "
                                         "inputs, an LSTM over the last 30 minutes, gated self-attention, trained "
                                         "with focal loss.",
    "WQI Spline-GAM": "NEW. Predicts the continuous Water Quality Index as a sum of one smooth spline curve per "
                      "sensor, then applies the fixed WQI bands (<10 Excellent, 10-20 Good, 20-30 Fair, 30-40 Poor, "
                      "40+ Very Poor). Using the WQI number instead of only the five labels gives it far more to "
                      "learn from, keeps the classes in order, and lets every prediction be split exactly into "
                      "per-sensor contributions.",
}


def f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def main():
    b = json.loads((ROOT / "reports" / "benchmark.json").read_text())
    rec = b["recommended"]["model_name"]
    doc = docx.Document()
    doc.add_heading("Water Quality ML Layer: Model Descriptions and Results", 0)
    doc.add_paragraph(
        f"Generated from reports/benchmark.json ({b['generated']}). All models were trained on the same "
        f"training days and scored on the same {b['common_test_rows']:,} held-out test readings. Whole days are "
        "kept together in one split, and every water class appears in training, validation and test. "
        "Macro F1 averages the F1 score of the five classes equally. The new-river score trains a model "
        "on one site and tests it on the other.")

    table = doc.add_table(rows=1, cols=6)
    table.style = "Light Grid Accent 1"
    for c, h in zip(table.rows[0].cells, ["Model", "Macro F1", "Accuracy", "New-river F1",
                                         "Old claimed F1", "Delivered files, old test"]):
        c.text = h
    for m in sorted(b["models"], key=lambda r: -(r["test"] or {}).get("macro_f1", 0)):
        t = m["test"] or {}
        cells = table.add_row().cells
        cells[0].text = m["short"] + (" (recommended)" if m["model"] == rec else "")
        cells[1].text = f(t.get("macro_f1"))
        cells[2].text = f(t.get("accuracy"))
        cells[3].text = f((m["cross_site"] or {}).get("mean_macro_f1"))
        cells[4].text = f(m["legacy_claimed_f1"], 2)
        cells[5].text = f(m["legacy_rerun_f1"])

    for i, m in enumerate(b["models"], 1):
        t = m["test"] or {}
        doc.add_heading(f"{i}. {m['short']}", 1)
        doc.add_paragraph(DESCRIPTIONS.get(m["model"], ""))
        pc = ", ".join(f"{k} {f(v, 2)}" for k, v in (t.get("per_class_f1") or {}).items())
        doc.add_paragraph(f"Test: macro F1 {f(t.get('macro_f1'))}, accuracy {f(t.get('accuracy'))}, "
                          f"ordinal MAE {f(t.get('ordinal_mae'))}. Per class: {pc}.")
        if m["cross_site"]:
            doc.add_paragraph(f"New river (trained on one site, tested on the other): "
                              f"macro F1 {f(m['cross_site']['mean_macro_f1'])}.")

    doc.add_heading("Caveat", 1)
    doc.add_paragraph("Every number comes from two sites in 2019-20. No model has seen the Kerala river, so field "
                      "predictions are indicative until checked against lab measurements.")
    # replace python-docx's template placeholders (author "python-docx", 2013 dates)
    now = datetime.now()
    props = doc.core_properties
    props.title = "Water Quality ML Layer: Model Descriptions and Results"
    props.author = props.last_modified_by = ""
    props.comments = ""
    props.created = props.modified = now
    out = ROOT / "Water_Quality_Model_Descriptions.docx"
    doc.save(out)
    print(f"Document saved to {out}")


if __name__ == "__main__":
    main()
