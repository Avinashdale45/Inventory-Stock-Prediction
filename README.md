# 📦Stock Risk Predictor  (Stockout vs Overstock)

A machine learning project that predicts whether an inventory item is at risk of **stockout** or **overstock**, so procurement and supply-chain teams can act before it costs sales or holding cost. The model is deployed as an interactive **Streamlit** app.

> **Live demo:** https://inventory-stock-prediction.streamlit.app/

---

## Business objective

Reduce inventory costs and lost sales by flagging items at risk of stockout or overstock, supporting proactive decisions in procurement, demand planning and supply-chain management.

## Features

- **Single item prediction:** enter stock, demand, lead time and other details to get the risk class, the stockout probability, stock gap, days of cover and a suggested action (with an indicative order quantity).
- **Batch prediction:** upload a CSV/XLSX of items, get predictions for every row (highest risk first), and download the results.
- **Data insights:** class balance, stock vs reorder point, stock gap distribution and stockout rate by category.
- **Model performance:** model comparison, confusion matrix, feature importances and classification report.

## Dataset

`stock_risk_prediction_dataset.xlsx`: 5,000 rows × 11 columns, no missing values.

| Column | Description |
|---|---|
| current_stock | Units currently in inventory |
| avg_daily_demand | Average units sold per day |
| lead_time_days | Days to receive stock after ordering |
| reorder_point | Stock level at which to reorder |
| sales_last_30_days | Units sold in the last 30 days |
| stock_turnover_ratio | Sales / inventory |
| forecast_error | Predicted vs actual demand (units) |
| season | peak / off-peak |
| item_category | essential / non-essential |
| supplier_reliability | high / low |
| **stock_status** (target) | `stockout` (457 rows, 9.1%) or `overstock` (4,543 rows, 90.9%) |

## Approach

1. **EDA:** the classes are imbalanced (about 9% stockout), so F1 / recall / precision on the stockout class are used instead of accuracy alone.
2. **Feature engineering:** `stock_gap`, `days_of_cover`, `lead_time_demand`, `cover_vs_lead`, `stock_to_rop`.
3. **Preprocessing:** median imputation and scaling for numeric features, one-hot encoding for categoricals, all inside one scikit-learn pipeline.
4. **Models:** Logistic Regression, Random Forest and Gradient Boosting, compared with 5-fold CV on an 80% train split and scored on a 20% hold-out set.

## Results (20% hold-out set)

| Model | CV F1 | CV ROC-AUC | Test accuracy |
|---|---|---|---|
| Logistic Regression | 0.922 | 1.000 | 0.982 |
| Random Forest | 0.996 | 1.000 | 1.000 |
| **Gradient Boosting** | **0.997** | **1.000** | **1.000** |

### ⚠️ Important finding

In this dataset the label follows a simple rule: **`stockout` exactly when `current_stock < reorder_point`** (true for 5,000 of 5,000 rows). That is why every model scores near-perfectly, and why `stock_gap` is the top feature. When `current_stock` and `reorder_point` are removed, the remaining columns give a ROC-AUC of only about 0.52, which is no better than guessing. On real inventory data, labels will be noisier and results lower, so validate the model on fresh data before relying on it.

## Project structure

```
├── app.py                          # Streamlit app
├── stock_utils.py                  # Shared features, pipeline and helpers
├── train.py                        # Trains models and saves model.joblib
├── Stock_Risk_Prediction.ipynb     # Full analysis notebook
├── stock_risk_prediction_dataset.xlsx
├── model.joblib                    # Trained model used by the app
├── requirements.txt
└── README.md
```

## Run locally

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt

python train.py          # optional: retrain and regenerate model.joblib
streamlit run app.py
```

Keep the dataset `.xlsx` in the same folder as `app.py`. If `model.joblib` is missing or incompatible with your scikit-learn version, the app retrains it automatically in a few seconds.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository (all files in the repo root).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, pick the repository and branch, and set **Main file path** to `app.py`.
4. In **Advanced settings** choose Python 3.11 or 3.12, then click **Deploy**.

## Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · Streamlit · joblib
