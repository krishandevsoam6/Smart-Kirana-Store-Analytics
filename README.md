# Smart Kirana Store Analytics & Demand Prediction System

A Streamlit dashboard for Favorita retail sales analysis and demand estimation.

## Project contents

- `src/app.py` — Streamlit dashboard.
- `src/train_model.py` — model training, validation, testing and report generation.
- `models/demand_model.pkl` — saved Extra Trees model bundle from the supplied project.
- `data/favorita/processed_train.csv` — 5,000-row dashboard data sample.
- `data/favorita/stores.csv`, `oil.csv`, `holidays_events.csv` — supporting tables.
- `report/` — model comparison, evaluation, prediction and feature-importance outputs.

## Run the existing dashboard

1. Install Python (use a version compatible with the pinned packages).
2. Open a terminal in the project root.
3. Create and activate a virtual environment.
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Run:

   ```bash
   streamlit run src/app.py
   ```

The saved model and report CSVs are already included. The dashboard data file is a 5,000-row sample to keep the GitHub repository compact.

## Live prediction data requirement

For reliable live prediction, place the original full Favorita `train.csv` at `data/favorita/train.csv`. The live prediction tab now calculates `sales_lag_1`, `sales_lag_7`, `sales_lag_14`, `sales_lag_28`, `sales_rolling_mean_7` and `sales_rolling_mean_28` automatically from records strictly before the selected prediction date. It no longer silently substitutes missing historical features with imputed defaults. The raw file is excluded from GitHub by `.gitignore` because it is large.

## Retrain the model

The original Favorita `train.csv` is intentionally not included because it is a large raw dataset and should be obtained from its official Kaggle dataset page. Place the full `train.csv` in `data/favorita/` before running:

```bash
python src/train_model.py
```

The training script also uses the included `stores.csv`, `oil.csv` and `holidays_events.csv`. Do not retrain using the 5,000-row dashboard sample if you want to reproduce the reported model results.

## Important note about live prediction

The saved training model uses historical lag and rolling-sales features. The current dashboard's live prediction form does not calculate those historical features from prior store/family records; the pipeline fills missing feature values. Treat live prediction as a demonstration until that feature-generation logic is aligned with training.

## Dataset and attribution

The project uses the Corporación Favorita Grocery Sales Forecasting dataset. Download the full raw data from Kaggle and follow its terms of use. The sample included here is only for demonstrating the dashboard.
