"""Exploration figures for the report (python src/eda.py)."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "reports"; OUT.mkdir(exist_ok=True)
dev = pd.read_csv(ROOT / "data/train_test.csv", parse_dates=["date"])
val = pd.read_csv(ROOT / "data/validation.csv", parse_dates=["date"])
dev["rpm"] = dev.posted_rate / dev.distance
c = {"Dry Van": "#064A56", "Flatbed": "#C77D2B", "Reefer": "#6A8FB0"}

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)
for e, g in dev.groupby("equipment"):
    ax[0].scatter(g.distance, g.posted_rate, s=1.5, alpha=.25, color=c[e], label=e)
ax[0].set(title="Rate vs distance (r=0.91)", xlabel="miles", ylabel="posted rate ($)"); ax[0].legend(markerscale=6)
ax[1].hist(np.log10(dev.rpm), bins=120, color="#064A56"); ax[1].set(title="Rate per mile (log10): ~1% contaminated tails", xlabel="log10 $/mile")
m = pd.concat([dev, val]).groupby("date").market_index.mean()
ax[2].plot(m.index, m.values, color="#064A56"); ax[2].axvline(pd.Timestamp("2025-11-01"), color="#C77D2B", ls="--")
ax[2].set(title="Daily market_index (dashed = start of validation)"); ax[2].tick_params(axis="x", rotation=30)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "eda_overview.png"); print("saved eda_overview.png")

bt = pd.read_csv(OUT / "backtest_results.csv")
piv = bt.pivot(index="fold", columns="model", values="MAE")
piv = piv.loc[sorted(piv.index, key=lambda s: bt.fold.tolist().index(s))]
fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=150)
cols = ["#B9C6CA", "#8FA9B0", "#5B8794", "#064A56"]
piv.plot.bar(ax=ax, color=cols, width=.8); ax.set_ylabel("MAE ($, clean rows)"); ax.set_xlabel("")
ax.set_title("Time-ordered backtests: lower is better", loc="left", fontweight="bold")
ax.tick_params(axis="x", rotation=15); ax.legend(fontsize=7.5, frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "backtest_mae.png"); print("saved backtest_mae.png")
