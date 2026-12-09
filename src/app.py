
# ============================================================
# SMART KIRANA STORE ANALYTICS & DEMAND PREDICTION SYSTEM
# FAVORITA DATASET - STREAMLIT DASHBOARD
# ============================================================

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "favorita" / "processed_train.csv"
MODEL_PATH = PROJECT_DIR / "models" / "demand_model.pkl"

REPORT_DIR = PROJECT_DIR / "report"

EVALUATION_PATH = REPORT_DIR / "model_evaluation.csv"
COMPARISON_PATH = REPORT_DIR / "model_comparison.csv"
PREDICTIONS_PATH = REPORT_DIR / "demand_predictions.csv"
IMPORTANCE_PATH = REPORT_DIR / "feature_importance.csv"

MAX_ROWS = 5000
RANDOM_STATE = 42


# ============================================================
# 2. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Smart Kirana Store Analytics",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Smart Kirana Store Analytics")

st.markdown(
    "### Retail Sales Analysis | Machine Learning | Demand Prediction"
)

st.divider()


# ============================================================
# 3. LOAD DATASET
# ============================================================

@st.cache_data
def load_data():

    if not DATA_PATH.exists():
        return None

    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Use the same 5000-row sample size as the project
    if len(df) > MAX_ROWS:
        df = df.sample(
            n=MAX_ROWS,
            random_state=RANDOM_STATE
        ).copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["sales"] = pd.to_numeric(
        df["sales"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "sales", "family", "store_nbr"]
    )

    return df.reset_index(drop=True)


@st.cache_data
def load_prediction_history():
    """
    Load the original Favorita training history for reliable lag features.
    The 5,000-row dashboard sample is not suitable for calculating complete
    store/family history because it is a random sample.
    """
    history_path = PROJECT_DIR / "data" / "favorita" / "train.csv"

    if not history_path.exists():
        return None

    history = pd.read_csv(
        history_path,
        usecols=["date", "store_nbr", "family", "sales"],
        low_memory=False
    )

    history["date"] = pd.to_datetime(history["date"], errors="coerce")
    history["sales"] = pd.to_numeric(history["sales"], errors="coerce")
    history["store_nbr"] = pd.to_numeric(history["store_nbr"], errors="coerce")

    history = history.dropna(
        subset=["date", "store_nbr", "family", "sales"]
    )
    history = history[history["sales"] >= 0].copy()

    return history.sort_values(
        ["store_nbr", "family", "date"]
    ).reset_index(drop=True)


@st.cache_data
def load_store_metadata():
    path = PROJECT_DIR / "data" / "favorita" / "stores.csv"
    if path.exists():
        stores = pd.read_csv(path)
        if "store_nbr" in stores.columns:
            stores["store_nbr"] = pd.to_numeric(
                stores["store_nbr"], errors="coerce"
            )
            return stores.drop_duplicates("store_nbr").set_index("store_nbr")
    return None


@st.cache_data
def load_holiday_dates():
    path = PROJECT_DIR / "data" / "favorita" / "holidays_events.csv"
    if not path.exists():
        return set()

    holidays = pd.read_csv(path)
    if "date" not in holidays.columns:
        return set()

    dates = pd.to_datetime(holidays["date"], errors="coerce").dropna()
    return set(dates.dt.date.tolist())


def build_live_prediction_row(
    history,
    selected_store,
    selected_family,
    prediction_date,
    promotion,
    oil_price,
    holiday,
    store_metadata
):
    """
    Build inference features with the same historical lag/rolling logic
    used in train_model.py. Only records strictly before prediction_date
    are used, preventing future-data leakage.
    """
    date = pd.Timestamp(prediction_date)

    previous = history[
        (history["store_nbr"] == selected_store)
        & (history["family"] == selected_family)
        & (history["date"] < date)
    ].sort_values("date")

    if previous.empty:
        raise ValueError(
            "No historical sales records exist before this date for the "
            "selected store and product family. Choose another combination "
            "or an earlier prediction date with available history."
        )

    sales_values = previous["sales"].astype(float).tolist()

    def lag_value(period):
        return sales_values[-period] if len(sales_values) >= period else np.nan

    row = {
        "family": selected_family,
        "store_nbr": selected_store,
        "onpromotion": promotion,
        "dcoilwtico": oil_price,
        "is_holiday": holiday,
        "year": date.year,
        "month": date.month,
        "day": date.day,
        "day_of_week": date.dayofweek,
        "week_of_year": int(date.isocalendar().week),
        "quarter": date.quarter,
        "is_weekend": int(date.dayofweek >= 5),
        "sales_lag_1": lag_value(1),
        "sales_lag_7": lag_value(7),
        "sales_lag_14": lag_value(14),
        "sales_lag_28": lag_value(28),
        "sales_rolling_mean_7": float(np.mean(sales_values[-7:])),
        "sales_rolling_mean_28": float(np.mean(sales_values[-28:]))
    }

    # Attach the store attributes used by the training model.
    if store_metadata is not None and selected_store in store_metadata.index:
        store_row = store_metadata.loc[selected_store]
        for col in ["type", "city", "state", "cluster"]:
            if col in store_row.index:
                row[col] = store_row[col]

    return row, len(previous)


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


# ============================================================
# 5. LOAD REPORT FILES
# ============================================================

@st.cache_data
def load_report(path):

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


df = load_data()
model_bundle = load_model()
prediction_history = load_prediction_history()
store_metadata = load_store_metadata()
holiday_dates = load_holiday_dates()

evaluation_df = load_report(EVALUATION_PATH)
comparison_df = load_report(COMPARISON_PATH)
predictions_df = load_report(PREDICTIONS_PATH)
importance_df = load_report(IMPORTANCE_PATH)


# ============================================================
# 6. DATASET VALIDATION
# ============================================================

if df is None:
    st.error("Dataset not found: data/favorita/processed_train.csv")
    st.stop()

required_columns = [
    "date",
    "sales",
    "family",
    "store_nbr"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()


# ============================================================
# 7. SIDEBAR FILTERS
# ============================================================

st.sidebar.title("🛒 Dashboard Controls")
st.sidebar.subheader("Date Filter")

min_date = df["date"].min().date()
max_date = df["date"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

filtered_df = df.copy()

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

    start_date, end_date = date_range

    filtered_df = filtered_df[
        filtered_df["date"].dt.date.between(
            start_date,
            end_date
        )
    ]

families = sorted(
    filtered_df["family"].dropna().unique()
)

selected_families = st.sidebar.multiselect(
    "Select Product Families",
    families
)

if selected_families:

    filtered_df = filtered_df[
        filtered_df["family"].isin(selected_families)
    ]


# ============================================================
# 8. BUSINESS OVERVIEW
# ============================================================

st.subheader("Business Overview")

total_sales = filtered_df["sales"].sum()
average_sales = filtered_df["sales"].mean()
total_stores = filtered_df["store_nbr"].nunique()
total_families = filtered_df["family"].nunique()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Sales", f"{total_sales:,.2f}")
c2.metric("Average Sales", f"{average_sales:,.2f}")
c3.metric("Total Stores", total_stores)
c4.metric("Product Families", total_families)

st.caption(f"Dashboard dataset sample: {len(df):,} rows")

st.divider()


# ============================================================
# 9. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview",
    "📦 Product Analysis",
    "🏬 Store Analysis",
    "🧹 Data Quality",
    "🤖 ML Evaluation",
    "🔮 Live Prediction"
])


# ============================================================
# TAB 1: OVERVIEW
# ============================================================

with tab1:

    st.header("Monthly Sales Analysis")

    monthly = filtered_df.copy()

    monthly["month"] = (
        monthly["date"].dt.to_period("M").astype(str)
    )

    monthly_sales = (
        monthly.groupby("month")["sales"].sum()
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    monthly_sales.plot(
        kind="line",
        marker="o",
        ax=ax
    )

    ax.set_xlabel("Month")
    ax.set_ylabel("Total Sales")
    ax.set_title("Monthly Sales Trend")
    ax.grid(alpha=0.3)

    plt.xticks(rotation=45)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Recent Sales Records")

    st.dataframe(
        filtered_df.sort_values(
            "date",
            ascending=False
        ).head(20),
        use_container_width=True
    )


# ============================================================
# TAB 2: PRODUCT ANALYSIS
# ============================================================

with tab2:

    st.header("Product Family Analysis")

    family_sales = (
        filtered_df.groupby("family")["sales"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    family_sales.sort_values().plot(
        kind="barh",
        ax=ax
    )

    ax.set_xlabel("Sales")
    ax.set_title("Top 10 Product Families")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Product Sales Table")

    family_table = (
        filtered_df.groupby("family")
        .agg(
            Total_Sales=("sales", "sum"),
            Average_Sales=("sales", "mean"),
            Records=("sales", "count")
        )
        .sort_values(
            "Total_Sales",
            ascending=False
        )
        .reset_index()
    )

    st.dataframe(
        family_table,
        use_container_width=True
    )

    st.download_button(
        "Download Product Report",
        family_table.to_csv(index=False),
        "product_report.csv",
        "text/csv"
    )


# ============================================================
# TAB 3: STORE ANALYSIS
# ============================================================

with tab3:

    st.header("Store Performance Analysis")

    store_sales = (
        filtered_df.groupby("store_nbr")["sales"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    store_sales.sort_values().plot(
        kind="barh",
        ax=ax
    )

    ax.set_xlabel("Sales")
    ax.set_title("Top 10 Stores")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    store_table = (
        filtered_df.groupby("store_nbr")
        .agg(
            Total_Sales=("sales", "sum"),
            Average_Sales=("sales", "mean")
        )
        .sort_values(
            "Total_Sales",
            ascending=False
        )
        .reset_index()
    )

    st.subheader("Store Sales Report")

    st.dataframe(
        store_table,
        use_container_width=True
    )


# ============================================================
# TAB 4: DATA QUALITY
# ============================================================

with tab4:

    st.header("Data Quality Analysis")

    missing_values = df.isnull().sum().sum()
    duplicate_rows = df.duplicated().sum()

    c1, c2, c3 = st.columns(3)

    c1.metric("Dataset Rows", len(df))
    c2.metric("Missing Values", int(missing_values))
    c3.metric("Duplicate Rows", int(duplicate_rows))

    st.subheader("Missing Values by Column")

    missing_table = (
        df.isnull().sum()
        .reset_index()
    )

    missing_table.columns = [
        "Column",
        "Missing Values"
    ]

    st.dataframe(
        missing_table,
        use_container_width=True
    )

    st.subheader("Sales Distribution")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        df["sales"].dropna(),
        bins=40
    )

    ax.set_xlabel("Sales")
    ax.set_ylabel("Frequency")
    ax.set_title("Sales Distribution")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    if "onpromotion" in df.columns:

        st.subheader("Promotion Analysis")

        promotion_table = (
            df.groupby("onpromotion")["sales"]
            .mean()
            .reset_index()
        )

        st.dataframe(
            promotion_table,
            use_container_width=True
        )


# ============================================================
# TAB 5: MACHINE LEARNING EVALUATION
# ============================================================

with tab5:

    st.header("Machine Learning Model Evaluation")

    if model_bundle is not None:

        best_model = model_bundle.get(
            "best_model_name",
            model_bundle.get("model_type", "Trained Model")
        )

        st.success(f"Selected Model: {best_model}")

        metrics = model_bundle.get("metrics", {})

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "MAE",
            f"{metrics.get('MAE', 0):.2f}"
        )

        c2.metric(
            "RMSE",
            f"{metrics.get('RMSE', 0):.2f}"
        )

        c3.metric(
            "R2 Score",
            f"{metrics.get('R2', 0):.4f}"
        )

        if "R2" in metrics:
            st.caption(
                f"R² percentage-style display: {metrics['R2'] * 100:.2f}% "
                "(R² is not classification accuracy.)"
            )

    else:

        st.warning("Model file not found.")

    st.subheader("Model Comparison")

    if not comparison_df.empty:

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

        if "R2" in comparison_df.columns and "Model" in comparison_df.columns:

            fig, ax = plt.subplots(figsize=(8, 4))

            ax.bar(
                comparison_df["Model"].astype(str),
                comparison_df["R2"]
            )

            ax.set_ylabel("R² Score")
            ax.set_title("Model Comparison")

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

    st.subheader("Final Test Results")

    if not evaluation_df.empty:

        st.dataframe(
            evaluation_df,
            use_container_width=True
        )

    st.subheader("Actual vs Predicted Sales")

    if not predictions_df.empty:

        if (
            "actual_sales" in predictions_df.columns
            and "predicted_sales" in predictions_df.columns
        ):

            chart_data = predictions_df.head(100)

            fig, ax = plt.subplots(figsize=(11, 5))

            ax.plot(
                chart_data["actual_sales"].values,
                label="Actual Sales"
            )

            ax.plot(
                chart_data["predicted_sales"].values,
                label="Predicted Sales"
            )

            ax.set_xlabel("Test Records")
            ax.set_ylabel("Sales")
            ax.legend()
            ax.grid(alpha=0.3)

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.dataframe(
                predictions_df.head(100),
                use_container_width=True
            )

    else:

        st.info("Prediction report not found.")

    st.subheader("Feature Importance")

    if not importance_df.empty:

        st.dataframe(
            importance_df.head(20),
            use_container_width=True
        )


# ============================================================
# TAB 6: LIVE DEMAND PREDICTION
# ============================================================

with tab6:

    st.header("Live Demand Prediction")

    if model_bundle is None:
        st.error("Model not found. First run src/train_model.py.")

    elif prediction_history is None:
        st.warning(
            "Historical training data is required for reliable live prediction. "
            "Place the original Favorita train.csv file at "
            "data/favorita/train.csv. The 5,000-row dashboard sample is not "
            "sufficient to calculate the model's historical lag features."
        )
        st.code("data/favorita/train.csv")

    else:

        model = model_bundle["model"]
        features = model_bundle.get(
            "feature_columns",
            model_bundle.get("features", [])
        )

        family_options = sorted(
            prediction_history["family"].dropna().unique()
        )
        store_options = sorted(
            prediction_history["store_nbr"].dropna().unique()
        )

        history_max_date = prediction_history["date"].max().date()
        default_prediction_date = (
            pd.Timestamp(history_max_date) + pd.Timedelta(days=1)
        ).date()

        col1, col2 = st.columns(2)

        with col1:
            selected_family = st.selectbox(
                "Select Product Family",
                family_options
            )
            selected_store = st.selectbox(
                "Select Store Number",
                store_options
            )

        with col2:
            prediction_date = st.date_input(
                "Select Prediction Date",
                value=default_prediction_date,
                min_value=history_max_date
            )
            promotion = st.number_input(
                "Items on Promotion",
                min_value=0,
                value=0,
                step=1
            )

        # Use the most recent known oil price as a sensible default.
        oil_path = PROJECT_DIR / "data" / "favorita" / "oil.csv"
        default_oil = 0.0
        if oil_path.exists():
            oil_df = pd.read_csv(oil_path)
            if {"date", "dcoilwtico"}.issubset(oil_df.columns):
                oil_df["date"] = pd.to_datetime(
                    oil_df["date"], errors="coerce"
                )
                oil_df["dcoilwtico"] = pd.to_numeric(
                    oil_df["dcoilwtico"], errors="coerce"
                )
                known_oil = oil_df.dropna(
                    subset=["date", "dcoilwtico"]
                ).sort_values("date")
                if not known_oil.empty:
                    default_oil = float(known_oil.iloc[-1]["dcoilwtico"])

        oil_price = st.number_input(
            "Oil Price",
            min_value=0.0,
            value=default_oil,
            step=0.1
        )

        holiday_default = int(prediction_date in holiday_dates)
        holiday = st.selectbox(
            "Is Holiday?",
            [0, 1],
            index=holiday_default,
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        st.caption(
            "Historical lag and rolling-average features are calculated "
            "automatically from earlier records for the selected store and family."
        )

        if st.button(
            "Predict Sales",
            type="primary",
            use_container_width=True
        ):
            try:
                row, history_records = build_live_prediction_row(
                    history=prediction_history,
                    selected_store=selected_store,
                    selected_family=selected_family,
                    prediction_date=prediction_date,
                    promotion=promotion,
                    oil_price=oil_price,
                    holiday=holiday,
                    store_metadata=store_metadata
                )

                input_df = pd.DataFrame([row])

                # Preserve the exact feature names and order from training.
                for feature in features:
                    if feature not in input_df.columns:
                        input_df[feature] = np.nan

                input_df = input_df[features]

                prediction = float(model.predict(input_df)[0])
                prediction = max(0.0, prediction)

                st.success("Sales Prediction Completed!")
                st.metric("Predicted Sales", f"{prediction:,.2f}")

                st.write("Prediction Date:", prediction_date)
                st.write("Product Family:", selected_family)
                st.write("Store Number:", selected_store)
                st.caption(
                    f"Historical records used for this store/product family: "
                    f"{history_records:,}"
                )
                st.caption(
                    "Prediction uses only historical records dated before "
                    "the selected prediction date."
                )

                with st.expander("View Prediction Features"):
                    st.dataframe(input_df, use_container_width=True)

            except Exception as error:
                st.error(f"Prediction Error: {error}")


# ============================================================
# 10. ABOUT PROJECT
# ============================================================

st.divider()

st.subheader("About Smart Kirana Store Analytics")

st.write(
    """
    Smart Kirana Store Analytics & Demand Prediction System
    is a retail analytics and machine learning project.

    It uses the Favorita Kaggle retail dataset to analyse
    sales patterns across product families, stores and dates.

    The system uses a trained machine learning model to
    estimate sales based on store, product and calendar
    information.
    """
)

st.markdown("""
**Technologies Used:**

- Python
- Pandas
- NumPy
- Scikit-learn
- Extra Trees Regressor
- Random Forest Regressor
- Joblib
- Streamlit
- Matplotlib
""")

st.info(
    "Dataset Note: This project uses the Favorita Kaggle "
    "retail dataset as a proxy for kirana-store analytics. "
    "It is not data collected directly from an Indian kirana shop."
)


# ============================================================
# 11. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        Smart Kirana Store Analytics & Demand Prediction System
        <br>
        Retail Analytics | Data Mining | Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
