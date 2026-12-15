"""End-to-end pipeline.  Run:  python src/pipeline.py

1. rolling-origin (time-ordered) backtests  -> reports/backtest_results.csv
2. refit on ALL labeled data (Jan-Oct 2025)
3. predict data/validation.csv                -> validation_predictions.csv
4. fill data/december_chart_inputs.csv (predicted_rate column, in place)
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURES, TARGET, build_date_table, make_features

ROOT = Path(__file__).resolve().parents[1]
BETA = 0.10          # log-rate per unit of daily market_index (tuned on backtests)
ANCHOR_DAYS = 14     # window used to estimate the current market level
SEEDS = [0, 1, 2, 3, 4]
# date-identifying features are excluded from the trees on purpose (see report)
TREE_FEATURES = [c for c in FEATURES if c not in (
    "mi_day", "mi_prev", "mi_next", "mi_roll7", "qs_day", "dow", "dom", "is_holiday_week")]
PARAMS = dict(objective="huber", alpha=0.3, n_estimators=600, learning_rate=0.04, num_leaves=31,
              min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              verbose=-1)


def outlier_mask(df: pd.DataFrame) -> pd.Series:
    """True for rows with a plausible rate-per-mile (used only for evaluation + anchor)."""
    rpm = df[TARGET] / df["distance"]
    band = pd.qcut(df["distance"], 20, labels=False)
    ratio = rpm / rpm.groupby([df["equipment"], band]).transform("median")
    return (ratio > 0.6) & (ratio < 1.8)


class RateModel:
    """log(rate) = intercept + BETA*(daily_market_index-1) + LightGBM(load features) + anchor."""

    def fit(self, X: pd.DataFrame, y: pd.Series, dates: pd.Series, clean: pd.Series):
        self.c0 = y.mean()
        off = self.c0 + BETA * (X["mi_day"].values - 1)
        self.models = [lgb.LGBMRegressor(**PARAMS, random_state=s).fit(X[TREE_FEATURES], y, init_score=off)
                       for s in SEEDS]
        resid = y.values - (self._tree(X) + off)
        last = dates.max()
        recent = ((dates >= last - pd.Timedelta(days=ANCHOR_DAYS - 1)) & clean).values
        self.anchor = float(resid[recent].mean())      # latest un-explained market level
        self.last_date = last
        return self

    def _tree(self, X):
        return np.mean([m.predict(X[TREE_FEATURES]) for m in self.models], axis=0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        off = self.c0 + BETA * (X["mi_day"].values - 1)
        return np.exp(self._tree(X) + off + self.anchor)


def metrics(t, p):
    e = p - t
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), MAPE=(np.abs(e) / t).mean() * 100)


def backtest(dev, X, y, clean):
    month = dev["date"].dt.month
    folds = [("train Jan-May -> test Jun-Jul", 5, [6, 7]), ("train Jan-Jun -> test Jul-Aug", 6, [7, 8]),
             ("train Jan-Jul -> test Aug-Sep", 7, [8, 9]), ("train Jan-Aug -> test Sep-Oct", 8, [9, 10]),
             ("train Jan-Sep -> test Oct", 9, [10])]
    rows = []
    for name, last, tm in folds:
        tr, te = month <= last, month.isin(tm)
        t = dev.loc[te, TARGET].values
        k = clean[te].values
        preds = {}
        # baseline: median $/mile by equipment x distance band (no market info)
        rpm = dev[TARGET] / dev["distance"]
        band = pd.qcut(dev["distance"], 20, labels=False)
        med = rpm[tr & clean].groupby([dev.loc[tr & clean, "equipment"], band[tr & clean]]).median()
        preds["1. baseline median $/mi (equip x distance band)"] = np.array(
            [med.get(kk, rpm.median()) for kk in zip(dev.loc[te, "equipment"], band[te])]) * dev.loc[te, "distance"].values
        # plain LightGBM on every feature, no structure
        m = lgb.LGBMRegressor(**{**PARAMS, "objective": "huber"}, random_state=0).fit(X[tr], y[tr])
        preds["2. LightGBM, all features (incl. date-level)"] = np.exp(m.predict(X[te]))
        # structured model without anchor
        rm = RateModel().fit(X[tr], y[tr], dev.loc[tr, "date"], clean[tr])
        a = rm.anchor; rm.anchor = 0.0
        preds["3. + linear market term, tree on load features"] = rm.predict(X[te])
        rm.anchor = a
        preds["4. + latest market-level anchor (FINAL)"] = rm.predict(X[te])
        for k_, p in preds.items():
            rows.append(dict(fold=name, model=k_, **{f"{a_}": v for a_, v in metrics(t[k], p[k]).items()},
                             MAE_all_rows=metrics(t, p)["MAE"]))
    return pd.DataFrame(rows)


def main():
    dev = pd.read_csv(ROOT / "data/train_test.csv", parse_dates=["date"])
    val = pd.read_csv(ROOT / "data/validation.csv", parse_dates=["date"])
    dec = pd.read_csv(ROOT / "data/december_chart_inputs.csv", parse_dates=["date"])
    dec["predicted_rate"] = np.nan
    tmpl = pd.read_csv(ROOT / "data/validation_predictions_template.csv")
    (ROOT / "reports").mkdir(exist_ok=True)

    dev = dev.sort_values("date").reset_index(drop=True)
    clean = outlier_mask(dev)
    print(f"rate outliers flagged (excluded from metrics/anchor only): {(~clean).sum()} ({(~clean).mean():.2%})")

    # Build December chart rows: only date changes. Market features come from that date's
    # validation loads (label-free); coordinates come from the city lookup in the dev data.
    pk = dev.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    dl = dev.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    dec_x = dec.copy()
    dec_x[["pickup_lat", "pickup_lon"]] = pk.loc[dec_x["pickup"]].values
    dec_x[["delivery_lat", "delivery_lon"]] = dl.loc[dec_x["delivery"]].values
    dt = build_date_table([dev, val])
    day = dt.set_index("date")
    dec_x["market_index"] = day.loc[dec_x["date"], "mi_day"].values
    dec_x["quote_signal"] = day.loc[dec_x["date"], "qs_day"].values

    X = make_features(dev, dt)
    y = np.log(dev[TARGET])

    bt = backtest(dev, X, y, clean)
    bt.to_csv(ROOT / "reports/backtest_results.csv", index=False)
    pd.set_option("display.width", 250)
    print(bt.round(2).to_string(index=False))
    print("\nMean over folds (clean rows):")
    summ = bt.groupby("model")[["MAE", "RMSE", "MAPE", "MAE_all_rows"]].mean().round(2)
    print(summ)
    summ.to_csv(ROOT / "reports/backtest_summary.csv")

    model = RateModel().fit(X, y, dev["date"], clean)
    print(f"\nfinal anchor (latest market level, log pts): {model.anchor:+.4f}")

    # validation predictions
    pred_val = model.predict(make_features(val, dt))
    out = tmpl[["load_id"]].merge(pd.DataFrame({"load_id": val["load_id"], "predicted_rate": pred_val.round(2)}),
                                  on="load_id", how="left")
    assert len(out) == 12000 and out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)

    # December chart predictions
    dec_out = dec.copy()
    dec_out["predicted_rate"] = model.predict(make_features(dec_x, dt)).round(2)
    dec_out.to_csv(ROOT / "data/december_chart_inputs.csv", index=False)
    print(dec_out[["date", "predicted_rate"]].describe())

    json.dump(dict(anchor=model.anchor, beta=BETA, n_dev=len(dev), n_outliers=int((~clean).sum())),
              open(ROOT / "reports/final_model_info.json", "w"))
    imp = pd.Series(np.mean([m.booster_.feature_importance("gain") for m in model.models], axis=0),
                    index=TREE_FEATURES).sort_values(ascending=False)
    (imp / imp.sum()).round(4).to_csv(ROOT / "reports/feature_importance.csv", header=["gain_share"])
    print(imp.div(imp.sum()).round(3).head(10))


if __name__ == "__main__":
    main()
