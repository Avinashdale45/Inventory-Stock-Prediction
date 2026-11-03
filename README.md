# 📦 Inventory Stock Risk Prediction

A machine learning project that predicts whether an inventory item is at risk of **stockout** or **overstock**, deployed as an interactive **Streamlit** web app.

Built as part of the ExcelR Data Science program by **Avinash Dale and Team**.

## Business Problem
- **Overstock** increases holding costs and blocks money in inventory.
- **Stockout** causes lost sales and poor customer satisfaction.

**Objective:** minimize inventory-related costs and lost sales by accurately predicting the stock status of each item, so procurement and supply chain teams can act early.

## Dataset
- 5,000 records, 11 columns (Excel file)
- Target: `stock_status` (stockout / overstock)

| Feature | Description | Type |
|---|---|---|
| current_stock | Units available in inventory | Numeric |
| avg_daily_demand | Average units demanded per day | Numeric |
| lead_time_days | Days to receive stock after ordering | Numeric |
| reorder_point | Stock level at which to reorder | Numeric |
| sales_last_30_days | Quantity sold in past 30 days | Numeric |
| stock_turnover_ratio | Sales / inventory | Numeric |
| forecast_error | Predicted vs actual demand gap | Numeric |
| season | peak / off-peak | Categorical |
| item_category | essential / non-essential | Categorical |
| supplier_reliability | high / low | Categorical |

## Project Workflow
1. Data checks (duplicates, missing values)
2. Exploratory Data Analysis (distributions, correlation, categorical features vs target)
3. Preprocessing: encoding, 80/20 stratified train-test split, StandardScaler (fit on train only)
4. Model building: Logistic Regression, Decision Tree, Random Forest, XGBoost
5. Evaluation: Accuracy, Precision, Recall, F1 and stockout recall
6. Deployment with Streamlit

## Key Findings
- Only about 9% of items are stockouts, so the classes are imbalanced.
- All numeric features are bell-shaped and almost uncorrelated with each other.
- The final model correctly classified all 1,000 test rows (909 overstock, 91 stockout, 0 errors).

## Streamlit App
Enter 7 numeric values and 3 categorical choices, and the app shows the predicted risk, the stockout probability and a suggested action.

```bash
streamlit run app.py
```

## Installation
```bash
git clone <your-repo-link>
cd <repo-folder>
pip install -r requirements.txt
```

## Tech Stack
Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Streamlit

## Team
- Avinash Dale
- (add teammates here)
