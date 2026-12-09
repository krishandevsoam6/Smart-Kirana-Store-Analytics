
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "favorita"

RAW_PATH = DATA_DIR / "train.csv"
PROCESSED_PATH = DATA_DIR / "processed_train.csv"

STORES_PATH = DATA_DIR / "stores.csv"
OIL_PATH = DATA_DIR / "oil.csv"
HOLIDAYS_PATH = DATA_DIR / "holidays_events.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "report"

MODEL_PATH = MODEL_DIR / "demand_model.pkl"

MAX_ROWS = 5000
TARGET = "sales"
SEED = 42


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    print("\nLoading dataset...")

    if RAW_PATH.exists():

        print("Using original Kaggle train.csv")

        df = pd.read_csv(
            RAW_PATH,
            usecols=[
                "id",
                "date",
                "store_nbr",
                "family",
                "sales",
                "onpromotion"
            ],
            low_memory=False
        )

    elif PROCESSED_PATH.exists():

        print("Using processed_train.csv")

        df = pd.read_csv(
            PROCESSED_PATH,
            low_memory=False
        )

    else:
        raise FileNotFoundError(
            "Kaggle dataset not found!"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", TARGET, "store_nbr", "family"]
    )

    df = df[df[TARGET] >= 0].copy()

    # Store information
    if STORES_PATH.exists():

        stores = pd.read_csv(STORES_PATH)

        columns = [
            c for c in [
                "store_nbr",
                "type",
                "city",
                "state",
                "cluster"
            ]
            if c in stores.columns
        ]

        df = df.merge(
            stores[columns].drop_duplicates("store_nbr"),
            on="store_nbr",
            how="left"
        )

    # Oil price
    if OIL_PATH.exists():

        oil = pd.read_csv(OIL_PATH)

        oil["date"] = pd.to_datetime(
            oil["date"],
            errors="coerce"
        )

        df = df.merge(
            oil[["date", "dcoilwtico"]].drop_duplicates("date"),
            on="date",
            how="left"
        )

    if "dcoilwtico" not in df.columns:
        df["dcoilwtico"] = np.nan

    # Holidays
    if HOLIDAYS_PATH.exists():

        holidays = pd.read_csv(HOLIDAYS_PATH)

        holidays["date"] = pd.to_datetime(
            holidays["date"],
            errors="coerce"
        )

        holiday_dates = holidays[["date"]].dropna().drop_duplicates()

        holiday_dates["is_holiday"] = 1

        df = df.merge(
            holiday_dates,
            on="date",
            how="left"
        )

    if "is_holiday" not in df.columns:
        df["is_holiday"] = 0

    df["is_holiday"] = df["is_holiday"].fillna(0)

    print("Total source rows:", len(df))

    return df


# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

def add_features(df):

    print("\nCreating features...")

    df = df.sort_values(
        ["store_nbr", "family", "date"]
    ).reset_index(drop=True)

    # Calendar features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day

    df["day_of_week"] = (
        df["date"].dt.dayofweek
    )

    df["week_of_year"] = (
        df["date"].dt.isocalendar().week.astype(int)
    )

    df["quarter"] = df["date"].dt.quarter

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Historical sales features
    grouped = df.groupby(
        ["store_nbr", "family"],
        sort=False
    )[TARGET]

    df["sales_lag_1"] = grouped.shift(1)
    df["sales_lag_7"] = grouped.shift(7)
    df["sales_lag_14"] = grouped.shift(14)
    df["sales_lag_28"] = grouped.shift(28)

    # Rolling averages using only previous sales
    previous_sales = grouped.shift(1)

    df["sales_rolling_mean_7"] = (
        previous_sales.groupby(
            [df["store_nbr"], df["family"]]
        )
        .transform(
            lambda x: x.rolling(
                7,
                min_periods=1
            ).mean()
        )
    )

    df["sales_rolling_mean_28"] = (
        previous_sales.groupby(
            [df["store_nbr"], df["family"]]
        )
        .transform(
            lambda x: x.rolling(
                28,
                min_periods=1
            ).mean()
        )
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    print("Feature engineering completed.")

    return df


# ==========================================
# 4. SELECT 5000 ROWS
# ==========================================

def select_data(df):

    print("\nSelecting 5000 representative rows...")

    if len(df) > MAX_ROWS:

        df = df.sample(
            n=MAX_ROWS,
            random_state=SEED
        ).copy()

    df = df.sort_values(
        "date"
    ).reset_index(drop=True)

    print("Rows selected:", len(df))
    print("Unique dates:", df["date"].nunique())

    print(
        "Date range:",
        df["date"].min(),
        "to",
        df["date"].max()
    )

    if df["date"].nunique() < 10:

        raise ValueError(
            "Selected data covers fewer than 10 dates. "
            "Use original Kaggle train.csv."
        )

    return df


# ==========================================
# 5. TRAIN TEST SPLIT
# ==========================================

def split_data(df):

    dates = np.sort(
        df["date"].unique()
    )

    train_end = int(len(dates) * 0.70)
    valid_end = int(len(dates) * 0.85)

    train_dates = dates[:train_end]
    valid_dates = dates[train_end:valid_end]
    test_dates = dates[valid_end:]

    train = df[
        df["date"].isin(train_dates)
    ].copy()

    valid = df[
        df["date"].isin(valid_dates)
    ].copy()

    test = df[
        df["date"].isin(test_dates)
    ].copy()

    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("Train/test split failed.")

    print("\nDATA SPLIT")
    print("Training rows:", len(train))
    print("Validation rows:", len(valid))
    print("Testing rows:", len(test))

    return train, valid, test


# ==========================================
# 6. FEATURES
# ==========================================

def get_features(df):

    categorical = [
        c for c in [
            "family",
            "store_nbr",
            "type",
            "city",
            "state"
        ]
        if c in df.columns
    ]

    numeric = [
        c for c in [
            "onpromotion",
            "dcoilwtico",
            "is_holiday",
            "cluster",
            "year",
            "month",
            "day",
            "day_of_week",
            "week_of_year",
            "quarter",
            "is_weekend",
            "sales_lag_1",
            "sales_lag_7",
            "sales_lag_14",
            "sales_lag_28",
            "sales_rolling_mean_7",
            "sales_rolling_mean_28"
        ]
        if c in df.columns
    ]

    return categorical, numeric, categorical + numeric


# ==========================================
# 7. PREPROCESSING PIPELINE
# ==========================================

def create_pipeline(categorical, numeric, model):

    transformers = []

    if categorical:

        cat_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ])

        transformers.append(
            ("categorical", cat_pipeline, categorical)
        )

    if numeric:

        num_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ])

        transformers.append(
            ("numeric", num_pipeline, numeric)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# ==========================================
# 8. MODEL EVALUATION
# ==========================================

def evaluate_model(actual, predicted):

    predicted = np.maximum(
        predicted,
        0
    )

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }


# ==========================================
# 9. TRAIN AND COMPARE MODELS
# ==========================================

def train_models(
    train,
    valid,
    features,
    categorical,
    numeric
):

    models = {

        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=18,
            min_samples_leaf=2,
            max_features=0.9,
            n_jobs=-1,
            random_state=SEED
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=250,
            max_depth=22,
            min_samples_leaf=2,
            max_features=0.9,
            n_jobs=-1,
            random_state=SEED
        ),

        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=20,
            l2_regularization=1.0,
            random_state=SEED
        )
    }

    results = []
    trained_models = {}

    for name, estimator in models.items():

        print("\nTraining:", name)

        model = create_pipeline(
            categorical,
            numeric,
            estimator
        )

        model.fit(
            train[features],
            train[TARGET]
        )

        predictions = model.predict(
            valid[features]
        )

        score = evaluate_model(
            valid[TARGET],
            predictions
        )

        print(name, score)

        results.append({
            "Model": name,
            **score
        })

        trained_models[name] = model

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "R2",
        ascending=False
    ).reset_index(drop=True)

    return comparison, trained_models


# ==========================================
# 10. MAIN FUNCTION
# ==========================================

def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n================================")
    print("IMPROVED MODEL TRAINING STARTED")
    print("MAXIMUM MODELLING ROWS: 5000")
    print("================================")

    df = load_data()

    df = add_features(df)

    df = select_data(df)

    categorical, numeric, features = get_features(df)

    print("\nFeatures:", features)

    train, valid, test = split_data(df)

    comparison, trained_models = train_models(
        train,
        valid,
        features,
        categorical,
        numeric
    )

    # Save model comparison
    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    # Select best model using validation R2
    best_name = comparison.iloc[0]["Model"]

    best_model = trained_models[best_name]

    print("\nSelected model:", best_name)

    # Train final model on train + validation
    train_valid = pd.concat(
        [train, valid],
        ignore_index=True
    )

    print("\nTraining final model...")

    best_model.fit(
        train_valid[features],
        train_valid[TARGET]
    )

    # Final test evaluation
    test_predictions = best_model.predict(
        test[features]
    )

    test_metrics = evaluate_model(
        test[TARGET],
        test_predictions
    )

    print("\nFINAL TEST RESULTS")

    print("MAE:", test_metrics["MAE"])
    print("RMSE:", test_metrics["RMSE"])
    print("R2:", test_metrics["R2"])

    print(
        "R2 percentage-style display:",
        round(test_metrics["R2"] * 100, 2),
        "%"
    )

    print(
        "Note: R2 is not the same as classification accuracy."
    )

    # ======================================
    # 11. SAVE REPORTS
    # ======================================

    evaluation = pd.DataFrame([
        {
            "Dataset": "Validation",
            **comparison.iloc[0][
                ["MAE", "RMSE", "R2"]
            ].to_dict()
        },
        {
            "Dataset": "Test",
            **test_metrics
        }
    ])

    evaluation.to_csv(
        REPORT_DIR / "model_evaluation.csv",
        index=False
    )

    predictions_df = pd.DataFrame({

        "date": test["date"].values,

        "actual_sales": test[TARGET].values,

        "predicted_sales": np.maximum(
            test_predictions,
            0
        )
    })

    for col in ["store_nbr", "family"]:

        if col in test.columns:
            predictions_df[col] = test[col].values

    predictions_df.to_csv(
        REPORT_DIR / "demand_predictions.csv",
        index=False
    )

    # ======================================
    # 12. FEATURE IMPORTANCE
    # ======================================

    try:

        estimator = best_model.named_steps["model"]

        if hasattr(estimator, "feature_importances_"):

            names = (
                best_model
                .named_steps["preprocessor"]
                .get_feature_names_out()
            )

            importance_df = pd.DataFrame({

                "Feature": names,

                "Importance": estimator.feature_importances_

            }).sort_values(
                "Importance",
                ascending=False
            )

            importance_df.to_csv(
                REPORT_DIR / "feature_importance.csv",
                index=False
            )

    except Exception as error:

        print("Feature importance warning:", error)

    # ======================================
    # 13. SAVE MODEL
    # ======================================

    model_bundle = {

        "model": best_model,

        "features": features,

        "feature_columns": features,

        "categorical_columns": categorical,

        "numeric_columns": numeric,

        "target_column": TARGET,

        "metrics": test_metrics,

        "model_type": best_name,

        "dataset_rows_used": len(df),

        "training_rows": len(train),

        "validation_rows": len(valid),

        "test_rows": len(test),

        "prediction_type": (
            "Sales prediction using historical lag features"
        )
    }

    joblib.dump(
        model_bundle,
        MODEL_PATH,
        compress=3
    )

    # ======================================
    # 14. FINAL OUTPUT
    # ======================================

    print("\n================================")
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("================================")

    print("Rows used:", len(df))

    print("Selected model:", best_name)

    print("MAE:", round(test_metrics["MAE"], 4))

    print("RMSE:", round(test_metrics["RMSE"], 4))

    print("R2 Score:", round(test_metrics["R2"], 4))

    print("Model saved:", MODEL_PATH)

    print("Reports saved:", REPORT_DIR)

    print("================================")


# ==========================================
# 15. PROGRAM START
# ==========================================

if __name__ == "__main__":
    main()
