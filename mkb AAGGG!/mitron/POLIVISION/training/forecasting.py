
import os
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# NOTE: This module is a standalone reference/training-time script preserved
# from the original project. It is NOT imported by app.py — the Streamlit
# dashboard only reads the already-generated CSV/PKL/JSON artifacts in
# data/ and models/. This script is kept for documentation and for anyone
# who wants to regenerate the forecast artifacts from the master dataset.


# ============================================================
# DEFAULT PATHS (portable — relative to this file, no Colab/Drive dependency)
# ============================================================

_THIS_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_PATH = str(_THIS_DIR.parent)

DEFAULT_MASTER_PATH = os.path.join(
    DEFAULT_BASE_PATH,
    "data",
    "master_clean_2017_2026_corrected.csv"
)

DEFAULT_MODEL_PATH = os.path.join(
    DEFAULT_BASE_PATH,
    "models"
)

DEFAULT_RESULTS_PATH = os.path.join(
    DEFAULT_BASE_PATH,
    "outputs"
)


# ============================================================
# REQUIRED MODEL FILES
# ============================================================

PREMIUM_MODEL_FILE = (
    "final_premium_random_forest_tuned.pkl"
)

POLICIES_MODEL_FILE = (
    "final_policies_xgboost_tuned.pkl"
)

CONFIG_FILE = (
    "final_model_configuration.json"
)


# ============================================================
# LOAD PRODUCTION MODELS
# ============================================================

def load_production_models(
    model_path=DEFAULT_MODEL_PATH
):

    premium_path = os.path.join(
        model_path,
        PREMIUM_MODEL_FILE
    )

    policies_path = os.path.join(
        model_path,
        POLICIES_MODEL_FILE
    )

    config_path = os.path.join(
        model_path,
        CONFIG_FILE
    )

    if not os.path.exists(premium_path):
        raise FileNotFoundError(
            "Premium production model not found."
        )

    if not os.path.exists(policies_path):
        raise FileNotFoundError(
            "Policies production model not found."
        )

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            "Production configuration not found."
        )

    premium_model = joblib.load(
        premium_path
    )

    policies_model = joblib.load(
        policies_path
    )

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as f:

        configuration = json.load(f)

    return (
        premium_model,
        policies_model,
        configuration
    )


# ============================================================
# LOAD MASTER DATA
# ============================================================

def load_master_data(
    master_path=DEFAULT_MASTER_PATH
):

    if not os.path.exists(master_path):

        raise FileNotFoundError(
            "Master dataset not found: "
            + str(master_path)
        )

    df = pd.read_csv(
        master_path
    )

    if "Date" not in df.columns:

        raise ValueError(
            "Required Date column is missing."
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["Date"]
    )

    return df


# ============================================================
# FIND COLUMN NAMES
# ============================================================

def find_column(
    df,
    candidates
):

    for column in candidates:

        if column in df.columns:
            return column

    return None


# ============================================================
# CREATE MONTHLY TARGET HISTORY
# ============================================================

def create_monthly_history(
    df
):

    premium_column = find_column(
        df,
        [
            "Premium_Current_Month",
            "Premium"
        ]
    )

    policies_column = find_column(
        df,
        [
            "Policies_Current_Month",
            "Policies"
        ]
    )

    if premium_column is None:

        raise ValueError(
            "Premium target column not found."
        )

    if policies_column is None:

        raise ValueError(
            "Policies target column not found."
        )

    monthly = (
        df
        .groupby("Date", as_index=False)
        .agg(
            Premium_Current_Month=(
                premium_column,
                "sum"
            ),
            Policies_Current_Month=(
                policies_column,
                "sum"
            )
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )

    return monthly


# ============================================================
# CREATE FUTURE MONTHS
# ============================================================

def create_future_months(
    last_actual_date,
    horizon=6
):

    start_date = (
        pd.Timestamp(last_actual_date)
        + pd.DateOffset(months=1)
    )

    dates = pd.date_range(
        start=start_date,
        periods=horizon,
        freq="MS"
    )

    return dates


# ============================================================
# TIME FEATURES
# ============================================================

def create_time_features(
    date,
    first_date
):

    date = pd.Timestamp(date)
    first_date = pd.Timestamp(first_date)

    month = date.month

    quarter = (
        (month - 1) // 3
    ) + 1

    month_sin = np.sin(
        2 * np.pi * month / 12
    )

    month_cos = np.cos(
        2 * np.pi * month / 12
    )

    time_index = (
        (date.year - first_date.year) * 12
        + (date.month - first_date.month)
    )

    return {
        "Year": date.year,
        "Month": month,
        "Quarter": quarter,
        "Month_Sin": month_sin,
        "Month_Cos": month_cos,
        "Time_Index": time_index
    }


# ============================================================
# GET LAG
# ============================================================

def get_lag(
    series,
    date,
    months
):

    target_date = (
        pd.Timestamp(date)
        - pd.DateOffset(months=months)
    )

    values = series[
        series.index == target_date
    ]

    if len(values) == 0:
        return np.nan

    return values.iloc[-1]


# ============================================================
# GET ROLLING VALUES
# ============================================================

def get_rolling_mean(
    series,
    date,
    window
):

    end_date = (
        pd.Timestamp(date)
        - pd.DateOffset(months=1)
    )

    start_date = (
        end_date
        - pd.DateOffset(months=window - 1)
    )

    values = series[
        (series.index >= start_date)
        & (series.index <= end_date)
    ]

    if len(values) == 0:
        return np.nan

    return values.mean()


def get_rolling_std(
    series,
    date,
    window
):

    end_date = (
        pd.Timestamp(date)
        - pd.DateOffset(months=1)
    )

    start_date = (
        end_date
        - pd.DateOffset(months=window - 1)
    )

    values = series[
        (series.index >= start_date)
        & (series.index <= end_date)
    ]

    if len(values) < 2:
        return 0.0

    return values.std()


# ============================================================
# BUILD 65 FEATURE VECTOR
# ============================================================

def build_feature_vector(
    date,
    premium_series,
    policies_series,
    first_date,
    company,
    particulars,
    feature_names
):

    time_features = create_time_features(
        date,
        first_date
    )

    row = {}

    row.update(
        time_features
    )

    # --------------------------------------------------------
    # LAGS
    # --------------------------------------------------------

    lag_values = [1, 2, 3, 6, 12]

    for lag in lag_values:

        row[
            "Premium_Lag_" + str(lag)
        ] = get_lag(
            premium_series,
            date,
            lag
        )

        row[
            "Policies_Lag_" + str(lag)
        ] = get_lag(
            policies_series,
            date,
            lag
        )

    # --------------------------------------------------------
    # ROLLING FEATURES
    # --------------------------------------------------------

    for window in [3, 6, 12]:

        row[
            "Premium_Rolling_Mean_" + str(window)
        ] = get_rolling_mean(
            premium_series,
            date,
            window
        )

        row[
            "Premium_Rolling_Std_" + str(window)
        ] = get_rolling_std(
            premium_series,
            date,
            window
        )

        row[
            "Policies_Rolling_Mean_" + str(window)
        ] = get_rolling_mean(
            policies_series,
            date,
            window
        )

        row[
            "Policies_Rolling_Std_" + str(window)
        ] = get_rolling_std(
            policies_series,
            date,
            window
        )

    # --------------------------------------------------------
    # HISTORICAL FEATURES
    # --------------------------------------------------------

    previous_month = (
        pd.Timestamp(date)
        - pd.DateOffset(months=1)
    )

    previous_year = (
        pd.Timestamp(date)
        - pd.DateOffset(years=1)
    )

    row[
        "Historical_Premium_Previous_Month"
    ] = get_lag(
        premium_series,
        date,
        1
    )

    row[
        "Historical_Policies_Previous_Month"
    ] = get_lag(
        policies_series,
        date,
        1
    )

    previous_year_values_premium = (
        premium_series[
            (
                premium_series.index.year
                == previous_year.year
            )
            &
            (
                premium_series.index.month
                < date.month
            )
        ]
    )

    previous_year_values_policies = (
        policies_series[
            (
                policies_series.index.year
                == previous_year.year
            )
            &
            (
                policies_series.index.month
                < date.month
            )
        ]
    )

    if len(previous_year_values_premium) > 0:

        row[
            "Historical_Premium_Previous_YTD"
        ] = previous_year_values_premium.sum()

    else:

        row[
            "Historical_Premium_Previous_YTD"
        ] = 0.0

    if len(previous_year_values_policies) > 0:

        row[
            "Historical_Policies_Previous_YTD"
        ] = previous_year_values_policies.sum()

    else:

        row[
            "Historical_Policies_Previous_YTD"
        ] = 0.0

    # --------------------------------------------------------
    # COMPANY ONE-HOT ENCODING
    # --------------------------------------------------------

    company_feature = (
        "Company_" + str(company)
    )

    for feature in feature_names:

        if feature.startswith("Company_"):

            row[feature] = (
                1.0
                if feature == company_feature
                else 0.0
            )

    # --------------------------------------------------------
    # PARTICULAR ONE-HOT ENCODING
    # --------------------------------------------------------

    particulars_feature = (
        "Particulars_" + str(particulars)
    )

    for feature in feature_names:

        if feature.startswith(
            "Particulars_"
        ):

            row[feature] = (
                1.0
                if feature == particulars_feature
                else 0.0
            )

    # --------------------------------------------------------
    # CREATE DATAFRAME
    # --------------------------------------------------------

    feature_row = pd.DataFrame(
        [row]
    )

    # Add missing columns
    for feature in feature_names:

        if feature not in feature_row.columns:

            feature_row[feature] = 0.0

    # Remove extra columns
    feature_row = feature_row[
        [
            feature
            for feature in feature_names
        ]
    ]

    # Numeric conversion
    feature_row = feature_row.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Fill missing values
    feature_row = feature_row.replace(
        [np.inf, -np.inf],
        np.nan
    )

    feature_row = feature_row.fillna(0.0)

    return feature_row


# ============================================================
# PRODUCTION FORECAST
# ============================================================

def generate_forecast(
    master_path=DEFAULT_MASTER_PATH,
    model_path=DEFAULT_MODEL_PATH,
    results_path=DEFAULT_RESULTS_PATH,
    horizon=6
):

    premium_model, policies_model, configuration = (
        load_production_models(
            model_path
        )
    )

    df = load_master_data(
        master_path
    )

    # --------------------------------------------------------
    # TARGET COLUMNS
    # --------------------------------------------------------

    premium_column = find_column(
        df,
        [
            "Premium_Current_Month",
            "Premium"
        ]
    )

    policies_column = find_column(
        df,
        [
            "Policies_Current_Month",
            "Policies"
        ]
    )

    if premium_column is None:
        raise ValueError(
            "Premium target not found."
        )

    if policies_column is None:
        raise ValueError(
            "Policies target not found."
        )

    # --------------------------------------------------------
    # COMPANY / PARTICULAR COLUMNS
    # --------------------------------------------------------

    company_column = find_column(
        df,
        [
            "Company",
            "Company_Name"
        ]
    )

    particulars_column = find_column(
        df,
        [
            "Particulars",
            "Particular"
        ]
    )

    if company_column is None:

        raise ValueError(
            "Company column not found."
        )

    if particulars_column is None:

        raise ValueError(
            "Particulars column not found."
        )

    # --------------------------------------------------------
    # CLEAN DATA
    # --------------------------------------------------------

    df = df.copy()

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["Date"]
    )

    df = df.sort_values(
        "Date"
    )

    # --------------------------------------------------------
    # MODEL FEATURE NAMES
    # --------------------------------------------------------

    premium_features = list(
        getattr(
            premium_model,
            "feature_names_in_",
            []
        )
    )

    policies_features = list(
        getattr(
            policies_model,
            "feature_names_in_",
            []
        )
    )

    # Configuration fallback
    feature_names = []

    if len(premium_features) > 0:

        feature_names = premium_features

    elif len(policies_features) > 0:

        feature_names = policies_features

    else:

        feature_names = configuration.get(
            "feature_columns",
            []
        )

    if len(feature_names) != 65:

        raise ValueError(
            "Production model feature count is "
            + str(len(feature_names))
            + ", expected 65."
        )

    # --------------------------------------------------------
    # LAST ACTUAL MONTH
    # --------------------------------------------------------

    last_actual = df["Date"].max()

    first_actual = df["Date"].min()

    future_dates = create_future_months(
        last_actual,
        horizon
    )

    # --------------------------------------------------------
    # COMPANY / PARTICULAR COMBINATIONS
    # --------------------------------------------------------

    latest_rows = df[
        df["Date"] == last_actual
    ].copy()

    combinations = (
        latest_rows[
            [
                company_column,
                particulars_column
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # HISTORY DICTIONARY
    # --------------------------------------------------------

    history = {}

    for _, row in combinations.iterrows():

        company = row[
            company_column
        ]

        particulars = row[
            particulars_column
        ]

        subset = df[
            (df[company_column] == company)
            &
            (df[particulars_column] == particulars)
        ].copy()

        subset = (
            subset
            .groupby(
                "Date",
                as_index=True
            )
            .agg(
                Premium=(
                    premium_column,
                    "sum"
                ),
                Policies=(
                    policies_column,
                    "sum"
                )
            )
            .sort_index()
        )

        history[
            (
                str(company),
                str(particulars)
            )
        ] = subset

    # --------------------------------------------------------
    # RECURSIVE FORECAST
    # --------------------------------------------------------

    detailed_rows = []

    for forecast_date in future_dates:

        monthly_premium = 0.0
        monthly_policies = 0.0

        for _, combination in combinations.iterrows():

            company = combination[
                company_column
            ]

            particulars = combination[
                particulars_column
            ]

            key = (
                str(company),
                str(particulars)
            )

            if key not in history:

                history[key] = pd.DataFrame(
                    columns=[
                        "Premium",
                        "Policies"
                    ]
                )

            combo_history = history[key]

            premium_series = combo_history[
                "Premium"
            ].copy()

            policies_series = combo_history[
                "Policies"
            ].copy()

            X_future = build_feature_vector(
                forecast_date,
                premium_series,
                policies_series,
                first_actual,
                company,
                particulars,
                feature_names
            )

            # ------------------------------------------------
            # EXACT MODEL ORDER
            # ------------------------------------------------

            X_future = X_future[
                feature_names
            ]

            # ------------------------------------------------
            # PREDICTIONS
            # ------------------------------------------------

            premium_prediction = float(
                premium_model.predict(
                    X_future
                )[0]
            )

            policies_prediction = float(
                policies_model.predict(
                    X_future
                )[0]
            )

            # Prevent impossible negative forecasts
            premium_prediction = max(
                0.0,
                premium_prediction
            )

            policies_prediction = max(
                0.0,
                policies_prediction
            )

            monthly_premium += (
                premium_prediction
            )

            monthly_policies += (
                policies_prediction
            )

            detailed_rows.append(
                {
                    "Date": forecast_date,
                    "Company": company,
                    "Particulars": particulars,
                    "Premium_Forecast":
                        premium_prediction,
                    "Policies_Forecast":
                        policies_prediction
                }
            )

            # ------------------------------------------------
            # RECURSIVE HISTORY UPDATE
            # ------------------------------------------------

            new_row = pd.DataFrame(
                {
                    "Premium": [
                        premium_prediction
                    ],
                    "Policies": [
                        policies_prediction
                    ]
                },
                index=[
                    forecast_date
                ]
            )

            history[key] = pd.concat(
                [
                    combo_history,
                    new_row
                ]
            )

        print(
            "Forecasting:",
            forecast_date.strftime("%B %Y"),
            "| Premium:",
            round(monthly_premium, 2),
            "| Policies:",
            round(monthly_policies, 2)
        )

    # --------------------------------------------------------
    # DETAILED DATAFRAME
    # --------------------------------------------------------

    detailed_forecast = pd.DataFrame(
        detailed_rows
    )

    # --------------------------------------------------------
    # MONTHLY FORECAST
    # --------------------------------------------------------

    monthly_forecast = (
        detailed_forecast
        .groupby(
            "Date",
            as_index=False
        )
        .agg(
            Premium_Forecast=(
                "Premium_Forecast",
                "sum"
            ),
            Policies_Forecast=(
                "Policies_Forecast",
                "sum"
            )
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )

    monthly_forecast[
        "Month"
    ] = monthly_forecast[
        "Date"
    ].dt.strftime(
        "%B %Y"
    )

    # --------------------------------------------------------
    # SAFETY CHECKS
    # --------------------------------------------------------

    if len(monthly_forecast) != horizon:

        raise ValueError(
            "Forecast horizon check failed."
        )

    if (
        monthly_forecast[
            "Premium_Forecast"
        ] < 0
    ).any():

        raise ValueError(
            "Negative premium forecast detected."
        )

    if (
        monthly_forecast[
            "Policies_Forecast"
        ] < 0
    ).any():

        raise ValueError(
            "Negative policies forecast detected."
        )

    if monthly_forecast[
        "Premium_Forecast"
    ].isna().any():

        raise ValueError(
            "Missing premium forecast detected."
        )

    if monthly_forecast[
        "Policies_Forecast"
    ].isna().any():

        raise ValueError(
            "Missing policies forecast detected."
        )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    os.makedirs(
        results_path,
        exist_ok=True
    )

    detailed_path = os.path.join(
        results_path,
        "dynamic_6_month_production_forecast.csv"
    )

    monthly_path = os.path.join(
        results_path,
        "dynamic_6_month_forecast_dashboard.csv"
    )

    configuration_path = os.path.join(
        results_path,
        "dynamic_forecast_configuration.json"
    )

    detailed_forecast.to_csv(
        detailed_path,
        index=False
    )

    monthly_forecast.to_csv(
        monthly_path,
        index=False
    )

    forecast_configuration = {
        "forecast_type":
            "Dynamic Rolling 6-Month Production Forecast",

        "last_actual_month":
            str(last_actual),

        "forecast_start":
            str(future_dates[0]),

        "forecast_end":
            str(future_dates[-1]),

        "forecast_horizon":
            int(horizon),

        "recursive_forecasting":
            True,

        "future_actual_targets_used":
            False,

        "production_models_modified":
            False,

        "feature_count":
            len(feature_names),

        "company_particular_combinations":
            len(combinations),

        "premium_model":
            "Tuned Random Forest",

        "policies_model":
            "Tuned XGBoost"
    }

    with open(
        configuration_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            forecast_configuration,
            f,
            indent=4
        )

    return {
        "detailed":
            detailed_forecast,

        "monthly":
            monthly_forecast,

        "detailed_path":
            detailed_path,

        "monthly_path":
            monthly_path,

        "configuration_path":
            configuration_path
    }


# ============================================================
# SIMPLE DASHBOARD FUNCTION
# ============================================================

def run_forecast(
    master_path=DEFAULT_MASTER_PATH,
    model_path=DEFAULT_MODEL_PATH,
    results_path=DEFAULT_RESULTS_PATH,
    horizon=6
):

    return generate_forecast(
        master_path=master_path,
        model_path=model_path,
        results_path=results_path,
        horizon=horizon
    )
