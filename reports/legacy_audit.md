# Audit of the project as delivered (Nov 2026)

The original files are kept unchanged in `legacy/` (models and split data) and in
`../wq_ml_layer.zip` (everything). The re-run scores below are in
`legacy/legacy_rerun_results.json`.

## Claimed vs. actual scores of the delivered model files

The old write-up (`generate_docx.py`) said most models were poor. Re-running the
delivered model files on their own test set (after removing the 100
transplanted rows, see problem 1) gives:

| Model | Claimed macro F1 | Delivered files, re-run |
|---|---|---|
| Ordinal LR | 0.49 | 0.971 |
| LightGBM | 0.53 | 0.958 |
| Random Forest | 0.53 | 0.857 |
| Keras MLP | 0.24 | 0.852 |
| XGBoost | 0.53 | 0.818 |
| RBF SVM | 0.18 | 0.524 |
| Plain LSTM | 0.15 | 0.454 |
| TFT (PyTorch) | 0.56 | 0.449 |
| Bi-GRU + attention | 0.15 | 0.219 |
| Bi-LSTM + attention | 0.15 | 0.219 |
| *Always guess "Fair"* | - | *0.219* |

Only the TFT figure matched: it scored 0.559 on the test set as delivered,
and 0.449 once the transplanted rows are removed. `predict_server.py` (Oct 2026) already quoted
0.9704 for the no-site Ordinal LR, contradicting the write-up.

## Problems found

1. **Altered test set.** 50 "Very Poor" rows per site from early August
   (inside the training period) sat at the start of the test set. They were
   near-copies of training rows (median distance to the nearest training row
   0.05, against 2.7 for genuine test rows), so every model scored them
   perfectly. An Aug 4 log (`legacy/eval_out.txt`) shows 100 fewer test rows
   and 100 more training rows than the final split.
2. **Classes missing from the split.** All Excellent water was measured on
   29-31 Dec 2019. The "last 15% per site is test" split therefore left
   **1** Excellent reading in training. The TFT data copied that one window
   500 times.
3. **Broken saved models.** `resave_inference_models.py` copied weights by
   layer name; Keras had numbered the layers differently, so the attention
   and dense layers of `bigru_attn_infer.keras` / `lstm_attn_infer.keras`
   kept random weights. Those broken files were what got evaluated.
4. **Unfair comparison.** The sklearn models were refit on train+val, which
   includes about 2,500 Excellent readings; the sequence models were not.
   Their "validation" scores near 0.99 were on data they had trained on.
5. **Sequence windows crossed gaps.** Windows were cut across days, across
   the August hole and across split boundaries.
6. **Missing files.** No `artifacts/`, `reports/`, `*_no_site/` folders, and
   no `02_preprocess_split.py`, `08_*`, `09_train_tft_torch.py` sources, so
   the dashboard could not load a model and nothing could be re-run.

## What was done

See `README.md` and `reports/benchmark.md`. In short: a day-blocked split
with every class in every part (`02`), all models retrained like-for-like
(`03`, `06`, `09`), the missing scripts rebuilt (`02`, `08`, `09`, the TFT
verified to reproduce the original weights exactly), the save bug fixed
(`06` now saves working inference models itself), and one new model added
(`10_train_wqi_gam.py`).

Not recoverable: the step that produced `data/combined_clean.parquet` from
the raw sensor exports (`01_*`), because the raw files are not in the project.
