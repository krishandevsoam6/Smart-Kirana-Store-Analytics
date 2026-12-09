# Smart Kirana Store Analytics & Demand Prediction System

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

An end-to-end retail analytics and demand forecasting project built with Python, Pandas, Scikit-learn, and Streamlit. The application explores grocery sales patterns, compares regression models, presents model evaluation reports, and provides an interactive dashboard for exploring product-family and store-level performance.

> **Dataset Note:** This repository contains a 5,000-row processed sample for dashboard demonstration. It does not contain the complete original Favorita training dataset.

## Project Overview

Retail businesses need to understand how sales vary across products, stores, dates, promotions, and external factors. This project demonstrates a data-driven workflow for exploring those patterns and estimating product demand from historical information.

The Streamlit application provides an interactive view of the included sample data and saved model outputs. The training script prepares features, compares multiple regression algorithms, evaluates performance on time-ordered data, and saves the selected model and supporting reports.

## Key Features

- Retail sales data exploration and preprocessing.
- Business overview with aggregate sales, average sales, store count, and product-family count.
- Product-family sales analysis and downloadable product report.
- Store-level performance analysis.
- Data quality inspection.
- Comparison of Random Forest, Extra Trees, and HistGradientBoosting regression models.
- Model evaluation using MAE, RMSE, and R².
- Feature-importance and demand-prediction reports.
- Interactive Streamlit dashboard with a live prediction workflow.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data processing and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning and model evaluation |
| Streamlit | Interactive dashboard |
| Matplotlib | Data visualization |
| Joblib | Saving and loading trained models |

## Dataset

This project is based on the **Corporación Favorita Grocery Sales Forecasting** dataset.

Files included under `data/favorita/`:

| File | Description |
|---|---|
| `processed_train.csv` | Processed 5,000-row sample |
| `stores.csv` | Store metadata |
| `oil.csv` | Daily oil-price information |
| `holidays_events.csv` | Holiday and event information |

**Dataset details**
- Dashboard sample: 5,000 rows.
- Original full training data: not included.
- The sample is intended for demonstration and is not the complete source dataset.

## Machine Learning Workflow

1. Data loading and preparation.
2. Date parsing and missing-value handling.
3. Integration of store, oil-price, and holiday information.
4. Feature engineering using calendar, historical lag, and rolling-average features.
5. Selection of up to 5,000 records.
6. Chronological training, validation, and testing split.
7. Categorical encoding and numerical imputation.
8. Training and comparison of Random Forest, Extra Trees, and HistGradientBoosting.
9. Evaluation using MAE, RMSE, and R².
10. Saving the selected model and generated reports.

## Repository Structure

```text
Smart-Kirana-Store-Analytics/
├── data/
│   └── favorita/
│       ├── processed_train.csv
│       ├── stores.csv
│       ├── oil.csv
│       └── holidays_events.csv
├── models/
│   └── demand_model.pkl
├── report/
│   ├── demand_predictions.csv
│   ├── feature_importance.csv
│   ├── model_comparison.csv
│   └── model_evaluation.csv
├── src/
│   ├── app.py
│   └── train_model.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python
- Git
- VS Code or another code editor

### 1. Clone the repository

```bash
git clone https://github.com/krishandevsoam6/Smart-Kirana-Store-Analytics.git
cd Smart-Kirana-Store-Analytics
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run src/app.py
```

Open the local URL displayed in the terminal.

### 5. Retrain the model (optional)

The training script expects the original Favorita `train.csv` at:

```text
data/favorita/train.csv
```

Obtain the original dataset from Kaggle and place it at that location before running:

```bash
python src/train_model.py
```

The original raw training file is excluded from Git because of its size.

## Generated Reports

| Report | Purpose |
|---|---|
| `model_comparison.csv` | Comparison of candidate model metrics |
| `model_evaluation.csv` | Model evaluation results |
| `demand_predictions.csv` | Saved actual and predicted values |
| `feature_importance.csv` | Feature importance information |

Refer to the CSV reports for the actual numerical results.

## Limitations and Reproducibility

- The committed processed dataset contains a 5,000-row sample, not the complete Favorita dataset.
- Reproducing the full training workflow requires the original `train.csv`.
- Results from a small sample may differ from results obtained using the complete dataset.
- Meaningful history-based live predictions require historical records for the selected store and product family before the prediction date.
- This is an academic/demo project and has not been presented as a production-validated forecasting service.

## Future Improvements

- Add dashboard screenshots and a demonstration video.
- Deploy the Streamlit application.
- Add automated data validation and model monitoring.
- Evaluate forecasting performance on larger chronological holdout periods.
- Improve the prediction workflow with a reproducible historical feature-generation pipeline.

## Dataset Attribution

Corporación Favorita Grocery Sales Forecasting:

https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting

Please follow the dataset provider's terms and conditions.

---

**Author:** [krishandevsoam6](https://github.com/krishandevsoam6)
