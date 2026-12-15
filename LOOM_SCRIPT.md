# Loom script (2-3 min, camera on)

**0:00 Intro (10s)** "I predicted posted freight rates. Labeled data is Jan-Oct 2025, the 12,000 loads to predict are Nov-Dec 2025."

**0:10 Key findings (35s)**
- Distance explains most of the rate (r = 0.91); rate per mile falls with distance. Reefer > Flatbed > Dry Van.
- `market_index` is a daily market level (about 0.025 noise per load) with a weekly cycle; it drives rate level.
- The rate has an extra slow-moving market level that `market_index` does not explain (autocorrelation 0.96 day to day). This is why recent data matters.
- Origin and destination cities carry stable premiums; 8 cities appear only in validation.

**0:45 Data quality (30s)**
- 292 negative weights: sign errors, fixed with abs. Missing weight / market_index: flagged, market_index filled with that day's mean.
- About 1.4% of rates are contaminated (3.6x too high or under half). Huber loss for training; metrics reported with and without them.
- Validation has cities training never saw, so no city-ID features.

**1:15 Split and validation (30s)**
- Validation is the future, so random splits would leak. Five expanding-window backtests, e.g. train Jan-Aug and test Sep-Oct. This mirrors the real task.
- Found the plain tree model memorized date-level patterns and did worse than a simple baseline in the later folds.

**1:45 Model choice (30s)**
- Linear market term + LightGBM on load features (no date features) + anchor to the latest market level, 5 seeds.
- Backtest MAE: baseline 87.7, plain LightGBM 70.4, final 53.5 (about 24% better than plain LightGBM; wins every fold).

**2:15 Code walkthrough (30s)** Show `src/features.py` (clean + date table), `src/pipeline.py` `RateModel` class and `backtest()`, then the December chart from `score.py`.

**Limit to mention:** the anchor assumes the market level persists for 2 months; it did in every backtest, but it is the main risk.
