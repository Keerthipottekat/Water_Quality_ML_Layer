# Model benchmark -- river_water_quality

Generated 2026-11-30 by `11_benchmark.py`.

## How the models were tested

* **Split:** whole days per site are kept together and dealt into train / validation / test so that every water class appears in all three (`02_preprocess_split.py`). A 60-minute buffer separates the parts. All models train on the training days only.
* **Main table:** every model is scored on the same 10,652 test readings (of 11,022; sequence models need 30 minutes of history, so the first readings of each run are left out for everyone).
* **New river:** per-reading models retrained without Site on one site and tested on the other; mean macro F1 of the two directions.
* **Macro F1** averages the F1 of the five classes equally, so rare classes count as much as common ones.

## Results

| Model | Type | Macro F1 | Accuracy | Ordinal MAE | No-site F1 | New-river F1 | Claimed in old write-up | Delivered files (old test) |
|---|---|---|---|---|---|---|---|---|
| **WQI Spline-GAM** (new, recommended) | tabular (new) | 0.9982 | 0.9973 | 0.003 | 0.9973 | 0.9207 | - | - |
| Ordinal LR | tabular | 0.9383 | 0.8967 | 0.103 | 0.9037 | 0.7934 | 0.49 | 0.9708 |
| TFT | sequence | 0.9335 | 0.9014 | 0.099 | - | - | 0.56 | 0.4487 |
| Keras MLP | tabular | 0.8645 | 0.7935 | 0.206 | 0.9100 | 0.7430 | 0.24 | 0.8519 |
| RBF SVM | tabular | 0.8619 | 0.7905 | 0.210 | 0.8653 | 0.7216 | 0.18 | 0.5243 |
| Adaptive Bi-LSTM | sequence | 0.7532 | 0.7214 | 0.344 | - | - | 0.15 | 0.2186 |
| Plain LSTM | sequence | 0.7464 | 0.7103 | 0.358 | - | - | 0.15 | 0.4538 |
| Adaptive Bi-GRU | sequence | 0.7342 | 0.7001 | 0.365 | - | - | 0.15 | 0.2191 |
| XGBoost | tabular | 0.6882 | 0.7636 | 0.236 | 0.6904 | 0.8202 | 0.53 | 0.8182 |
| LightGBM | tabular | 0.6465 | 0.7580 | 0.242 | 0.6494 | 0.8193 | 0.53 | 0.9581 |
| Random Forest | tabular | 0.6420 | 0.7532 | 0.247 | 0.6483 | 0.8106 | 0.53 | 0.8567 |

## Per-class F1 (main table)

| Model | Excellent | Good | Fair | Poor | Very Poor |
|---|---|---|---|---|---|
| Random Forest | 0.0000 | 0.8759 | 0.7920 | 0.5422 | 1.0000 |
| XGBoost | 0.1946 | 0.8919 | 0.7961 | 0.5586 | 1.0000 |
| LightGBM | 0.0000 | 0.8802 | 0.7953 | 0.5568 | 1.0000 |
| Ordinal LR | 1.0000 | 0.9977 | 0.8807 | 0.8130 | 1.0000 |
| RBF SVM | 1.0000 | 0.9898 | 0.7850 | 0.5362 | 0.9984 |
| Keras MLP | 1.0000 | 0.9991 | 0.7872 | 0.5362 | 1.0000 |
| Plain LSTM | 1.0000 | 0.6556 | 0.7247 | 0.6328 | 0.7188 |
| Adaptive Bi-GRU | 0.9799 | 0.6516 | 0.7188 | 0.5923 | 0.7284 |
| Adaptive Bi-LSTM | 0.9789 | 0.6625 | 0.7335 | 0.6625 | 0.7284 |
| TFT | 0.9608 | 0.9877 | 0.8889 | 0.8301 | 1.0000 |
| WQI Spline-GAM | 1.0000 | 0.9986 | 0.9971 | 0.9951 | 1.0000 |

## New-river check in detail

| Model | Ganga->Sangam F1 | acc | Sangam->Ganga F1 | acc |
|---|---|---|---|---|
| Random Forest | 0.9467 | 0.9235 | 0.6746 | 0.8120 |
| XGBoost | 0.9126 | 0.9228 | 0.7278 | 0.8997 |
| LightGBM | 0.9172 | 0.9214 | 0.7214 | 0.8943 |
| Ordinal LR | 0.9082 | 0.9106 | 0.6787 | 0.8316 |
| RBF SVM | 0.8030 | 0.8458 | 0.6401 | 0.7943 |
| Keras MLP | 0.7980 | 0.8302 | 0.6880 | 0.8619 |
| WQI Spline-GAM | 0.9892 | 0.9864 | 0.8522 | 0.8837 |

## Recommendation

Deployed model: **WQI Spline-GAM** (no-site test macro F1 0.9973, accuracy 0.9959, new-river F1 0.9207). See `wqi_regressor.py` for how it works and `reports/legacy_audit.md` for what was wrong before.

Caveat: every number here comes from two sites on two rivers in 2019-20. No model has seen the Kerala river, so field predictions are indicative until checked against lab measurements.