# Freight Rate Prediction

Predicts `posted_rate` for each load in `data/validation.csv` (Nov-Dec 2025) from labeled loads in
`data/train_test.csv` (Jan-Oct 2025).

## Quick start

```bash
python -m pip install -r requirements.txt
python src/pipeline.py          # backtests + final fit + both prediction files (~1 min)
python src/eda.py               # figures used in the report
python src/make_report.py       # builds reports/Freight_Rate_Report.docx
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs.csv
```

Outputs

| File | What |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for all 12,000 validation loads |
| `data/december_chart_inputs.csv` | same file as provided, `predicted_rate` filled in |
| `scorer_results/candidate_december.png` | chart produced by the provided `score.py` |
| `reports/backtest_results.csv` | per-fold metrics for every model compared |
| `reports/Freight_Rate_Report.docx` | approach / split / chart report |

## Layout

```
src/features.py     cleaning + label-free feature engineering (shared by every step)
src/pipeline.py     time-ordered backtests, final fit, predictions
src/eda.py          exploration figures
src/make_report.py  report builder
score.py            provided scorer (unchanged)
```

## Approach in one paragraph

Validation data is the two months *after* the labeled data, so everything is validated with
**rolling-origin time splits** (never random). The model is
`log(rate) = intercept + 0.10*(daily market_index - 1) + LightGBM(load features) + market-level anchor`,
averaged over 5 seeds. Trees see distance, equipment, weight, lat/lon geography and `quote_signal` but
**no date-identifying features**, so they cannot memorize past dates. The anchor is the mean
unexplained residual over the last 14 labeled days, i.e. the latest market level, carried forward.
See `reports/Freight_Rate_Report.docx` for the evidence.

## Data issues handled

| Issue | Handling |
|---|---|
| 292 negative weights (sign errors) | `abs()` |
| 300 missing `weight`, 374 missing `market_index` | NaN + missing flags; `market_index` falls back to that day's mean |
| ~1.4% rate outliers (~3.6x too high or <0.5x $/mile) | kept in training with a Huber loss; excluded only from metrics and the anchor; reported both ways |
| 8 cities only in validation | no city-ID features; geography via lat/lon and distance |
| Validation dates absent from training | `market_index` aggregated per date (label-free) so every date, incl. each December day, has a value |
