# river_water_quality -- river water quality classifier

Predicts a reading's water quality class (Excellent / Good / Fair / Poor /
Very Poor) from five sensors: DO, pH, ORP, conductivity and temperature.
Trained on 98,891 one-minute readings from two sites (Ganga, Sangam), 2019-20.
`river_station.py` runs the chosen model live next to the ESP32 probe.

**Results:** `reports/benchmark.md`. **What was wrong before:** `reports/legacy_audit.md`.

## Recommended model: WQI Spline-GAM (new)

The class label is a banding of the Water Quality Index (WQI): under 10
Excellent, 10-20 Good, 20-30 Fair, 30-40 Poor, 40 or more Very Poor. The WQI is
almost exactly a sum of one smooth curve per sensor. So the model predicts the
WQI with one spline curve per sensor and then applies the bands
(`wqi_regressor.py`).

| | WQI Spline-GAM | Next best |
|---|---|---|
| Test macro F1 (held-out days) | **0.998** | Ordinal LR 0.938, TFT 0.934 |
| Without the Site input (deployed) | **0.997** | Keras MLP 0.910 |
| New river (train on one site, test on the other) | **0.921** | XGBoost 0.820 |

It also gives the estimated WQI, and splits each prediction exactly into
per-sensor contributions; the dashboard's "why" panel shows these.

## Run order

```
conda env create -f environment.yml && conda activate river_water_quality

python 02_preprocess_split.py            # day-blocked split, scaler, encodings
python 03_train_evaluate.py              # RF, XGBoost, LightGBM, Ordinal LR, RBF SVM, MLP
python 05_windowing.py                   # 10-step windows
python 06_train_sequence_models.py       # Plain LSTM, Bi-GRU, Bi-LSTM (~5 min CPU)
python 07_evaluate_sequence_models.py
python 08_build_tft_windows.py           # 30-step windows
python 09_train_tft_torch.py             # TFT (~8 min CPU)
python 10_train_wqi_gam.py               # WQI Spline-GAM (seconds)

python 02_preprocess_split.py --no-site  # deployment variant (no Site input)
python 03_train_evaluate.py --no-site
python 10_train_wqi_gam.py --no-site

python 11_benchmark.py                   # comparison, new-river check, picks the deployed model
python 04_export.py                      # optional: bundle the with-site model
python generate_docx.py                  # optional: Word summary from the benchmark
```

Field laptop: `pip install -r requirements.txt`, then `python river_station.py`
(or `--demo` without hardware). It loads the model named in
`artifacts_no_site/recommended_model.json`. The dashboard's **Test the model**
panel takes all five values by hand and predicts without touching the live
reading, Blynk or `samples.csv` (endpoint `POST /api/try`).

## Folders

| Path | Contents |
|---|---|
| `data/combined_clean.parquet` | the cleaned readings: start of the pipeline |
| `data/`, `data_no_site/` | splits and windows written by 02 / 05 / 08 |
| `models/`, `models_no_site/` | trained models |
| `artifacts/`, `artifacts_no_site/` | scaler, encodings, results, recommended model |
| `reports/` | `benchmark.md` / `.json`, `legacy_audit.md`, attention plots |
| `legacy/` | the models, splits and logs exactly as delivered, kept for comparison |

## Limits

* The script that built `combined_clean.parquet` from the raw sensor exports
  is not in the project, and neither are the raw files, so that step cannot
  be re-run.
* The data covers only part of the possible sensor values: DO never goes
  below 7.0 mg/L, pH rarely below 7.6 (minimum 6.9), ORP is -0.82 to 0.24 V.
  Outside these ranges the model answers wrongly (DO 0.1 mg/L scored
  "Excellent"), so `river_station.py` and `predict_server.py` give no class
  there. Ranges are in `artifacts_no_site/label_encodings.json`.
* The pH values are unusually high for river water (median 9.6, maximum near
  14). Confirm the data source and units before relying on the results.
* All scores come from two sites in 2019-20. No model has seen the Kerala
  river, so field predictions are indicative until checked against lab
  measurements.
* The WQI band edge at 10 (Excellent/Good) is inferred from the data: no
  reading falls between 7.45 and 10.81.
