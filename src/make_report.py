"""Builds reports/Freight_Rate_Report.docx from pipeline outputs (python src/make_report.py)."""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
summ = pd.read_csv(R / "backtest_summary.csv")
bt = pd.read_csv(R / "backtest_results.csv")
imp = pd.read_csv(R / "feature_importance.csv")

d = Document()
d.styles["Normal"].font.name = "Calibri"; d.styles["Normal"].font.size = Pt(10.5)
d.add_heading("Freight Rate Prediction: Approach and Validation", 0)


def para(t): d.add_paragraph(t)
def bullets(items):
    for i in items: d.add_paragraph(i, style="List Bullet")
def table(df, widths=None):
    t = d.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
    for i, c in enumerate(df.columns): t.rows[0].cells[i].text = str(c)
    for _, r in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(r): cells[i].text = f"{v:,.2f}" if isinstance(v, float) else str(v)


d.add_heading("1. Task and data", 1)
para("Predict posted_rate for 12,000 loads in validation.csv (1 Nov to 31 Dec 2025) using 48,000 labeled loads "
     "(1 Jan to 31 Oct 2025). Features: pickup/delivery city and coordinates, distance, equipment, weight, date, "
     "market_index and quote_signal.")
d.add_picture(str(R / "eda_overview.png"), width=Inches(6.6))

d.add_heading("2. Data-quality issues and fixes", 1)
table(pd.DataFrame([
    ["292 negative weights (145 in validation)", "Sign errors (magnitudes match the rest): abs()"],
    ["300 missing weight, 374 missing market_index (165 / 249 in validation)", "Left as NaN with missing flags; market_index filled with that day's mean"],
    ["~1.4% rate outliers (3.6x too high, or under 0.5x of the equipment/distance norm)", "Huber loss in training; excluded only from metrics and the anchor; metrics shown both ways"],
    ["8 cities appear only in validation", "No city-ID features; geography enters through lat/lon, distance and bearing"],
    ["Validation dates are not in training", "market_index averaged per date (label-free) gives every date a market level"],
], columns=["Issue", "Handling"]))

d.add_heading("3. Split and validation approach", 1)
para("The validation set is the two months after the last labeled day, so a random split would leak future "
     "market conditions into training and overstate accuracy. Instead the labeled data is evaluated with "
     "rolling-origin (expanding window) backtests: always train on earlier months and test on the next one or two.")
bullets(["Fold 1: train Jan-May, test Jun-Jul", "Fold 2: train Jan-Jun, test Jul-Aug",
         "Fold 3: train Jan-Jul, test Aug-Sep", "Fold 4: train Jan-Aug, test Sep-Oct (closest to the real 2-month horizon)",
         "Fold 5: train Jan-Sep, test Oct"])
para("Metrics are MAE, RMSE and MAPE on rows without contaminated rates, with MAE on all rows also reported. "
     "The final model is refit on all 48,000 labeled loads. No labels from validation exist, and the only "
     "validation-derived input is the label-free daily average of market_index.")

d.add_heading("4. Model", 1)
para("log(rate) = intercept + 0.10 x (daily market_index - 1) + LightGBM(load features) + market-level anchor; "
     "LightGBM uses a Huber loss and is averaged over 5 seeds.")
bullets([
    "Trees see distance, equipment, weight, coordinates, bearing and quote_signal, but no date-identifying "
    "features. market_index and its neighbours are unique per date, so a free tree memorizes each date's level "
    "and degrades on new dates (in fold 4 plain LightGBM was worse than the baseline).",
    "The daily rate level has a persistent component that market_index does not explain (day-to-day residual "
    "autocorrelation 0.96, 0.55 at 30 days). The anchor is the mean model residual over the last 14 labeled days, "
    "carried forward. It improved every fold.",
    "Distance carries about 95% of tree gain (with log distance); the remainder is geography, equipment and quote_signal.",
])

d.add_heading("5. Results", 1)
s = summ.rename(columns={"model": "Model"}).round(2)
table(s)
para("")
d.add_picture(str(R / "backtest_mae.png"), width=Inches(6.4))
para("The final model cuts MAE by about 24% against plain LightGBM and about 39% against the simple baseline, "
     "and wins in all five folds. All-row MAE is higher for every model because contaminated rates cannot be predicted from the features.")
f = bt[bt.model.str.startswith("4.")][["fold", "MAE", "RMSE", "MAPE"]].round(2)
table(f)

d.add_heading("6. Fixed December prediction chart (produced by score.py)", 1)
d.add_picture(str(ROOT / "scorer_results/candidate_december.png"), width=Inches(6.6))
para("Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes. Predictions range about "
     "$812-$831 (mean ~$821), against a historical lane average of ~$823. The weekly pattern follows the daily "
     "market_index cycle, which has a 7-day rhythm. The inputs for each December day come from that date's validation loads.")

d.add_heading("7. Limitations", 1)
bullets(["The anchor assumes the latest market level persists for two months. It held in every backtest, but a regime shift would hurt (the market index did jump in April and July).",
         "Contaminated rates (~1.4%) are not predictable and set a floor on all-row error.",
         "The 8 validation-only cities rely on geographic features, which are less precise than per-city history."])

d.add_heading("8. Reproduce", 1)
para("pip install -r requirements.txt; python src/pipeline.py; python score.py --predictions validation_predictions.csv "
     "--december-predictions data/december_chart_inputs.csv")
d.save(R / "Freight_Rate_Report_v2.docx")
print("saved", R / "Freight_Rate_Report_v2.docx")
