# POLIVISION

**AI-Powered Insurance Analytics & Forecasting Dashboard**

POLIVISION is a Streamlit dashboard that analyzes historical Indian life
insurance industry data (2017–2026) and presents saved machine-learning
forecasts for premium and policy volumes. It is a read-only analytics layer:
it loads already-trained models and already-generated forecast files rather
than retraining anything at runtime.

---

## 1. Project overview

The dashboard reads a cleaned historical dataset plus pre-computed forecast
and model-evaluation artifacts, and presents them across 12 pages: executive
KPIs, historical trends, per-insurer analysis, category/business-mix
analysis, seasonality, model comparison, backtesting ("Actual vs
Predicted"), a 6-month forecast, auto-generated business insights, a data &
model health page, an FAQ/assumptions page, and an ad-hoc CSV upload/inspect
page.

## 2. Features

- Executive overview with KPI cards and headline trends
- Historical analysis with company/category/date filters
- Insurer-level and category-level breakdowns
- Seasonality analysis
- Model comparison table (Random Forest vs XGBoost, tuned vs untuned)
- Backtesting view ("Actual vs Predicted")
- 6-month forward forecast (premium and policies), read from a saved
  forecast file — the app does **not** retrain models on each run
- Automatically generated, descriptive business insights
- "Data & Model Health" diagnostic page (dataset coverage, artifact
  status, data-quality summary, discovered files)
- CSV download buttons on every analytical table
- Graceful handling of missing files, empty filters, and bad dates —
  the app shows a message instead of crashing

## 3. Technology stack

- **Streamlit** — dashboard UI
- **pandas / numpy** — data processing
- **Plotly** — charts
- **scikit-learn** — Random Forest premium model
- **XGBoost** — policies model
- **joblib** — model persistence

## 4. Project architecture

```text
DATA (master_clean_2017_2026_corrected.csv)
 ↓
PREPROCESSING (life_insurance_preprocessed_final.csv, training-time only)
 ↓
FEATURE ENGINEERING (lags, rolling stats, one-hot company/category — see
                      models/final_model_configuration.json)
 ↓
ML MODELS (models/final_premium_random_forest_tuned.pkl,
           models/final_policies_xgboost_tuned.pkl)
 ↓
FORECASTING (data/detailed_forecast.csv, data/company_summary.csv,
             data/company_particular_summary.csv)
 ↓
STREAMLIT DASHBOARD (app.py)
```

`app.py` recursively discovers its input files by name/type under the
project root (see `discover_files()`), so files may live at the project
root or inside `data/` / `models/` — no code changes are needed to move
files between those locations.

### Folder structure

```text
POLIVISION/
├── app.py                     # Streamlit entry point (single-file dashboard)
├── backtest_engine.py         # read-only inference engine for "Actual vs Predicted"
│                                # (used only when no saved backtest CSV is found)
├── data/
│   ├── master_clean_2017_2026_corrected.csv   # historical dataset (used)
│   ├── life_insurance_preprocessed_final.csv  # training-only feature matrix (not read by app.py)
│   ├── detailed_forecast.csv                  # 6-month forecast (used)
│   ├── company_summary.csv                    # forecast rollup by company
│   ├── company_particular_summary.csv         # forecast rollup by company+category
│   ├── dashboard_kpis.csv                     # small KPI reference table
│   └── model_test_comparison.csv              # model evaluation metrics (used on Model Comparison page)
├── models/
│   ├── final_premium_random_forest_tuned.pkl  # trained Random Forest (premium)
│   ├── final_policies_xgboost_tuned.pkl       # trained XGBoost (policies)
│   └── final_model_configuration.json         # feature list / model metadata
├── training/
│   └── forecasting.py          # reference training/forecast-generation script
│                                # (NOT imported by app.py — kept for documentation
│                                #  and for regenerating artifacts if needed)
├── outputs/                    # reserved for generated exports (empty by default)
├── .streamlit/
│   └── config.toml             # minimal theme/server config
├── requirements.txt
├── runtime.txt
├── .gitignore
└── README.md
```

## 5. Local installation

Requires Python 3.11 (see `runtime.txt`).

```bash
git clone <your-repo-url>
cd POLIVISION
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

## 6. Running the dashboard

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

## 7. Dataset description

`data/master_clean_2017_2026_corrected.csv` contains monthly premium and
policy figures per insurer and business category (2017–2026), including
current/previous month and YTD values and their percentage variation.
`data/life_insurance_preprocessed_final.csv` is the scaled, one-hot-encoded
feature matrix used to train the models; it is kept for reference and is
not read by the dashboard itself.

## 8. ML models

- **Premium** — tuned `RandomForestRegressor` (scikit-learn), trained on
  the feature set listed in `models/final_model_configuration.json`
  (lags, rolling means/std, calendar features, one-hot company/category).
- **Policies** — tuned `XGBRegressor` (XGBoost) on the same feature set.

Both models are loaded read-only with `joblib.load()` and cached with
`st.cache_resource` so they load once per server process, not once per
widget interaction. The dashboard never calls `.fit()`.

## 9. Backtesting ("Actual vs Predicted")

The original project bundle did not include a per-month actual-vs-predicted
file — only aggregate test-split metrics (`data/model_test_comparison.csv`).
To fill this in without inventing a new methodology, `backtest_engine.py`
reconstructs the same 65-feature vector used elsewhere in this project
(lags, rolling means/std, calendar features, YTD comparisons, one-hot
company/category — see `training/forecasting.py`) for the most recent 12
months of history, and runs `.predict()` with the already-saved models. This
is inference only; nothing is retrained. Predictions are clamped at zero,
matching the same non-negative rule the saved forecast already uses.

If you later add a real saved backtest CSV (columns like
`Date/Model/Target/Actual/Predicted`) anywhere under the project root, the
"Actual vs Predicted" page automatically prefers that file over the
computed fallback.

## 10. Forecasting

The "Future Forecast" page reads the saved 6-month forecast in
`data/detailed_forecast.csv` (and the company/category rollups) rather than
generating new predictions. If no forecast file is found, the page reports
this clearly instead of fabricating one. Forecast definitions, targets, and
feature columns are unchanged from the original project.

## 11. GitHub deployment

```bash
cd POLIVISION
git init
git add .
git commit -m "POLIVISION: portable Streamlit dashboard"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```

**Important — large model file:** `models/final_premium_random_forest_tuned.pkl`
is roughly 160 MB, which exceeds GitHub's 100 MB per-file limit for a normal
push. Choose one of:

- **Git LFS** (recommended):
  ```bash
  git lfs install
  git lfs track "*.pkl"
  git add .gitattributes
  git add models/*.pkl
  git commit -m "Track model files with Git LFS"
  git push -u origin main
  ```
  Streamlit Community Cloud pulls LFS files automatically on deploy.
- **GitHub Release asset**: upload the `.pkl` as a release asset and have
  the app download it on first run into `models/` if not already present.
- **Retrain a smaller model** (e.g. fewer/shallower trees) if repository
  size is a hard constraint for your hackathon submission.

Without one of these, `git push` will be rejected for that file.

## 12. Streamlit deployment

On [share.streamlit.io](https://share.streamlit.io):

```text
Repository: <your-github-username>/<your-repo-name>
Branch:     main
Main file:  app.py
```

No secrets are required for this app. If Git LFS is used, Streamlit Cloud
resolves LFS pointers automatically during build.

## 13. Team / project information

Hackathon project — Insurance Analytics & Forecasting ("POLIVISION").
Update this section with your team name and members before submission.

---

## Health check

The "Data & Model Health" page in the app reports, at a glance:

- Dataset coverage (start/end date, row count, insurers, categories)
- Whether each expected artifact (master dataset, forecast file, premium
  model, policies model) was found, and when it was last modified
- Per-column data-quality summary (dtype, missing count, unique count)
- The saved model configuration JSON
- Every file discovered under the project root

## Known limitations

- The premium Random Forest model was pickled with scikit-learn 1.6.1;
  `requirements.txt` pins this exact version to avoid
  `InconsistentVersionWarning` / potential prediction drift. If you retrain
  the models with a newer scikit-learn, update this pin.
- The exact XGBoost version used to train `final_policies_xgboost_tuned.pkl`
  could not be determined from the file alone; `requirements.txt` pins a
  modern 2.x release. If loading fails on deploy, check the error message
  for a version mismatch and adjust the pin.
- `training/forecasting.py` is preserved from the original project as
  documentation of the training/forecast-generation approach. It is not
  wired into `app.py` and was not part of the runtime dashboard in the
  original submission, so it was left as a standalone reference rather than
  integrated, per the instruction not to change working functionality
  unnecessarily.
