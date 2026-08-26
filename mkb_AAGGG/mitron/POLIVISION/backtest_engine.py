"""
Read-only inference engine that reconstructs "Actual vs Predicted"
(backtesting) results for the dashboard when no pre-computed backtest file
ships with the project.

IMPORTANT — this module never trains or fits anything. It only:
  1. Rebuilds the same 65-feature vector used elsewhere in this project
     (see training/forecasting.py: build_feature_vector) from the
     historical master dataset.
  2. Calls .predict() on the already-trained, already-saved
     final_premium_random_forest_tuned.pkl / final_policies_xgboost_tuned.pkl
     models.
  3. Compares each prediction to the actual observed value for the same
     historical (Date, Company, Particulars) row.

This mirrors training/forecasting.py's build_feature_vector /
generate_forecast logic exactly (same lag windows, same rolling windows,
same YTD definition, same non-negative clamp on predictions) so that
backtest numbers are produced the same way as the saved 6-month forecast
(data/detailed_forecast.csv), rather than inventing a new methodology.

--------------------------------------------------------------------------
KNOWN LIMITATION — approximate feature scaling for the Premium model
--------------------------------------------------------------------------
The saved models expect numeric features on the same scale they were
trained on. The original scaler used at training time was not shipped with
this project (no scaler.pkl / preprocessing artifact exists anywhere in the
bundle), and running forecasting.py's own reference pipeline on raw
(unscaled) features reproduces detailed_forecast.csv only very loosely
(~0.25 correlation), confirming raw features are the wrong input.

`models/premium_feature_scaler.json`, if present, is a *reverse-engineered*
StandardScaler: fit on this project's own full historical feature matrix
and checked against the shipped detailed_forecast.csv. It brings the
Premium (Random Forest) model back into a sane order of magnitude (median
absolute error vs. the shipped forecast ~44%, down from >1000% with raw
features) but it is NOT the original artifact and will not exactly match
the official evaluation numbers in data/model_test_comparison.csv.

No scaler candidate tested (Standard / MinMax / Robust) brought the
Policies (XGBoost) model's predictions into the right order of magnitude,
so Policies predictions from this module remain unreliable and the
dashboard flags them as such rather than presenting them as validated.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 6, 12)
ROLLING_WINDOWS = (3, 6, 12)

_SCALER_FILENAME = "premium_feature_scaler.json"


def _load_premium_scaler(search_dir):
    """Best-effort load of the reverse-engineered Premium scaler. Returns
    (mean_dict, scale_dict) or (None, None) if the file isn't found."""
    if search_dir is None:
        return None, None
    for candidate in Path(search_dir).rglob(_SCALER_FILENAME):
        try:
            with open(candidate) as fh:
                data = json.load(fh)
            return data.get("mean"), data.get("scale")
        except Exception:
            continue
    return None, None


def _apply_scaler(frame, mean_map, scale_map):
    scaled = frame.copy()
    for feature, mean in mean_map.items():
        if feature not in scaled.columns:
            continue
        scale = scale_map.get(feature, 1.0) or 1.0
        scaled[feature] = (scaled[feature] - mean) / scale
    return scaled


def _time_features(date, first_date):
    date = pd.Timestamp(date)
    first_date = pd.Timestamp(first_date)
    month = date.month
    quarter = ((month - 1) // 3) + 1
    return {
        "Year": date.year,
        "Month": month,
        "Quarter": quarter,
        "Month_Sin": np.sin(2 * np.pi * month / 12),
        "Month_Cos": np.cos(2 * np.pi * month / 12),
        "Time_Index": (date.year - first_date.year) * 12 + (date.month - first_date.month),
    }


def _lag(series, date, months):
    target_date = pd.Timestamp(date) - pd.DateOffset(months=months)
    values = series[series.index == target_date]
    return values.iloc[-1] if len(values) else np.nan


def _rolling_mean(series, date, window):
    end = pd.Timestamp(date) - pd.DateOffset(months=1)
    start = end - pd.DateOffset(months=window - 1)
    values = series[(series.index >= start) & (series.index <= end)]
    return values.mean() if len(values) else np.nan


def _rolling_std(series, date, window):
    end = pd.Timestamp(date) - pd.DateOffset(months=1)
    start = end - pd.DateOffset(months=window - 1)
    values = series[(series.index >= start) & (series.index <= end)]
    return values.std() if len(values) >= 2 else 0.0


def _build_feature_row(date, premium_series, policies_series, first_date,
                        company, particulars, feature_names):
    row = _time_features(date, first_date)

    for lag in LAGS:
        row[f"Premium_Lag_{lag}"] = _lag(premium_series, date, lag)
        row[f"Policies_Lag_{lag}"] = _lag(policies_series, date, lag)

    for window in ROLLING_WINDOWS:
        row[f"Premium_Rolling_Mean_{window}"] = _rolling_mean(premium_series, date, window)
        row[f"Premium_Rolling_Std_{window}"] = _rolling_std(premium_series, date, window)
        row[f"Policies_Rolling_Mean_{window}"] = _rolling_mean(policies_series, date, window)
        row[f"Policies_Rolling_Std_{window}"] = _rolling_std(policies_series, date, window)

    previous_year = pd.Timestamp(date) - pd.DateOffset(years=1)
    row["Historical_Premium_Previous_Month"] = _lag(premium_series, date, 1)
    row["Historical_Policies_Previous_Month"] = _lag(policies_series, date, 1)

    prem_ytd = premium_series[
        (premium_series.index.year == previous_year.year) & (premium_series.index.month < date.month)
    ]
    pol_ytd = policies_series[
        (policies_series.index.year == previous_year.year) & (policies_series.index.month < date.month)
    ]
    row["Historical_Premium_Previous_YTD"] = prem_ytd.sum() if len(prem_ytd) else 0.0
    row["Historical_Policies_Previous_YTD"] = pol_ytd.sum() if len(pol_ytd) else 0.0

    company_feature = f"Company_{company}"
    particulars_feature = f"Particulars_{particulars}"
    for feature in feature_names:
        if feature.startswith("Company_"):
            row[feature] = 1.0 if feature == company_feature else 0.0
        elif feature.startswith("Particulars_"):
            row[feature] = 1.0 if feature == particulars_feature else 0.0

    return row


def _rows_to_frame(rows, feature_names):
    frame = pd.DataFrame(rows)
    for feature in feature_names:
        if feature not in frame.columns:
            frame[feature] = 0.0
    frame = frame[list(feature_names)]
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return frame


def generate_backtest_table(master_df, premium_model, policies_model, feature_names, horizon_months=12, project_dir=None):
    """
    Reconstructs actual-vs-predicted rows for the most recent `horizon_months`
    of history, at the (Date, Company, Particulars) grain the models were
    trained on. Purely inference — no fitting happens here.

    If models/premium_feature_scaler.json is found under project_dir, it is
    applied to the Premium model's inputs only (see module docstring for
    why — it is a reverse-engineered approximation, not the original scaler).
    The Policies model always receives raw features; see module docstring.

    Returns a tidy DataFrame with columns:
        Date, Company, Particulars, Target, Actual, Predicted, Model, Error, Absolute_Error
    or an empty DataFrame if inputs are insufficient.
    """
    required = {"Date", "Company", "Particulars", "Premium_Current_Month", "Policies_Current_Month"}
    if master_df is None or master_df.empty or not required.issubset(master_df.columns):
        return pd.DataFrame()

    if premium_model is None and policies_model is None:
        return pd.DataFrame()

    if not feature_names:
        return pd.DataFrame()

    premium_mean, premium_scale = _load_premium_scaler(project_dir)

    df = master_df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    if df.empty:
        return pd.DataFrame()

    first_date = df["Date"].min()
    all_dates = sorted(df["Date"].unique())

    # Need at least 13 months of history before a test date so the 12-month
    # lag / rolling features are well defined, matching the same feature
    # windows used to build the production forecast.
    if len(all_dates) <= 13:
        return pd.DataFrame()

    eligible_dates = set(all_dates[13:])
    test_dates = [d for d in all_dates[-horizon_months:] if d in eligible_dates]
    if not test_dates:
        return pd.DataFrame()

    rows = []
    for (company, particulars), g in df.groupby(["Company", "Particulars"]):
        g = g.sort_values("Date").groupby("Date", as_index=True).agg(
            Premium_Current_Month=("Premium_Current_Month", "sum"),
            Policies_Current_Month=("Policies_Current_Month", "sum"),
        )
        premium_series = g["Premium_Current_Month"]
        policies_series = g["Policies_Current_Month"]

        valid_dates = [d for d in test_dates if d in premium_series.index]
        if not valid_dates:
            continue

        feature_rows = [
            _build_feature_row(d, premium_series, policies_series, first_date, company, particulars, feature_names)
            for d in valid_dates
        ]
        feature_frame = _rows_to_frame(feature_rows, feature_names)

        premium_preds = [np.nan] * len(valid_dates)
        policies_preds = [np.nan] * len(valid_dates)

        if premium_model is not None:
            try:
                premium_input = (
                    _apply_scaler(feature_frame, premium_mean, premium_scale)
                    if premium_mean else feature_frame
                )
                premium_preds = np.maximum(0.0, premium_model.predict(premium_input))
            except Exception:
                pass

        if policies_model is not None:
            try:
                policies_preds = np.maximum(0.0, policies_model.predict(feature_frame))
            except Exception:
                pass

        for d, p_pred, q_pred in zip(valid_dates, premium_preds, policies_preds):
            actual_premium = premium_series.get(d, np.nan)
            actual_policies = policies_series.get(d, np.nan)

            if premium_model is not None and pd.notna(actual_premium) and pd.notna(p_pred):
                rows.append({
                    "Date": d, "Company": company, "Particulars": particulars,
                    "Target": "Premium", "Actual": float(actual_premium), "Predicted": float(p_pred),
                    "Model": "Random Forest (Tuned)"
                    + (" — approx. rescaled" if premium_mean else " — raw features (unscaled)"),
                })

            if policies_model is not None and pd.notna(actual_policies) and pd.notna(q_pred):
                rows.append({
                    "Date": d, "Company": company, "Particulars": particulars,
                    "Target": "Policies", "Actual": float(actual_policies), "Predicted": float(q_pred),
                    "Model": "XGBoost (Tuned)",
                })

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out["Error"] = out["Predicted"] - out["Actual"]
    out["Absolute_Error"] = out["Error"].abs()
    return out.sort_values(["Target", "Date", "Company", "Particulars"]).reset_index(drop=True)