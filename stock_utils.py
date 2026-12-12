"""Shared helpers for training and the Streamlit app (kept in its own module so the saved model unpickles anywhere)."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report)

NUM = ["current_stock", "avg_daily_demand", "lead_time_days", "reorder_point",
       "sales_last_30_days", "stock_turnover_ratio", "forecast_error"]
CAT = ["season", "item_category", "supplier_reliability"]
ENG = ["stock_gap", "days_of_cover", "lead_time_demand", "cover_vs_lead", "stock_to_rop"]
TARGET, POS = "stock_status", "stockout"
DATA_NAME = "stock_risk_prediction_dataset.xlsx"


def find_data(base):
    base = Path(base)
    if (base / DATA_NAME).exists():
        return base / DATA_NAME
    for p in sorted(base.glob("*.xlsx")) + sorted(base.glob("*.csv")):
        if not p.name.startswith("~$"):
            return p
    return None


def load_data(path):
    path = str(path)
    df = pd.read_csv(path) if path.endswith(".csv") else pd.read_excel(path)
    for c in CAT + [TARGET]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.lower()
    return df.drop_duplicates().reset_index(drop=True)


def add_features(df):
    x = df.copy()
    x["stock_gap"] = x["current_stock"] - x["reorder_point"]
    x["days_of_cover"] = x["current_stock"] / x["avg_daily_demand"].replace(0, np.nan)
    x["lead_time_demand"] = x["avg_daily_demand"] * x["lead_time_days"]
    x["cover_vs_lead"] = x["days_of_cover"] - x["lead_time_days"]
    x["stock_to_rop"] = x["current_stock"] / x["reorder_point"].replace(0, np.nan)
    return x


def build_pipeline(clf):
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    prep = ColumnTransformer([("num", num, NUM + ENG), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("fe", FunctionTransformer(add_features)), ("prep", prep), ("clf", clf)])


def candidates():
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced",
                                               random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }


def split(df, seed=42):
    y = (df[TARGET] == POS).astype(int)
    return train_test_split(df[NUM + CAT], y, test_size=0.2, stratify=y, random_state=seed)


def run_comparison(df):
    """Cross-validate 3 models on the train split, evaluate each on the held-out test split."""
    Xtr, Xte, ytr, yte = split(df)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows, fitted = {}, {}
    for name, clf in candidates().items():
        pipe = build_pipeline(clf)
        s = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=["f1", "roc_auc"])
        pipe.fit(Xtr, ytr)
        pred, proba = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
        rows[name] = {"cv_f1": s["test_f1"].mean(), "cv_roc_auc": s["test_roc_auc"].mean(),
                      "test_precision": precision_score(yte, pred), "test_recall": recall_score(yte, pred),
                      "test_f1": f1_score(yte, pred), "test_roc_auc": roc_auc_score(yte, proba),
                      "test_accuracy": accuracy_score(yte, pred)}
        fitted[name] = (pipe, pred)
    res = pd.DataFrame(rows).T.round(4)
    best = res.sort_values(["cv_f1", "cv_roc_auc"], ascending=False).index[0]
    pipe, pred = fitted[best]
    cm = confusion_matrix(yte, pred)
    rep = pd.DataFrame(classification_report(yte, pred, target_names=["overstock", "stockout"], output_dict=True)).T.round(3)
    return dict(best=best, results=res, pipe=pipe, cm=cm, report=rep, importance=feature_importance(pipe))


def feature_importance(pipe):
    names = pipe.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    clf = pipe.named_steps["clf"]
    vals = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
    return pd.Series(vals / vals.sum(), index=names).sort_values(ascending=False)


def fit_final(df, name="RandomForest"):
    y = (df[TARGET] == POS).astype(int)
    return build_pipeline(candidates()[name]).fit(df[NUM + CAT], y)


def predict_df(model, df):
    X = df[NUM + CAT]
    p = model.predict_proba(X)[:, 1]
    f = add_features(X)
    out = pd.DataFrame({
        "predicted_status": np.where(p >= 0.5, "stockout", "overstock"),
        "stockout_probability": p.round(4),
        "stock_gap": f["stock_gap"].round(1).values,
        "days_of_cover": f["days_of_cover"].round(1).values,
        "suggested_order_qty": np.where(p >= 0.5, np.maximum(0, f["lead_time_demand"] - f["stock_gap"]), 0).round(0),
    }, index=df.index)
    return out
