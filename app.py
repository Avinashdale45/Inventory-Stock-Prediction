from pathlib import Path
import joblib, numpy as np, pandas as pd, streamlit as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stock_utils import (NUM, CAT, TARGET, POS, DATA_NAME, find_data, load_data, add_features,
                         run_comparison, fit_final, predict_df)

st.set_page_config(page_title="Stock Risk Predictor", page_icon="📦", layout="wide")
BASE = Path(__file__).resolve().parent   # every file is looked up next to app.py
C_OUT, C_OVER = "#e45756", "#4c78a8"

DATA = find_data(BASE)
if DATA is None:
    st.error(f"Dataset not found. Put the stock dataset (.xlsx) in this folder: {BASE}")
    up0 = st.file_uploader("...or upload the dataset here (xlsx/csv)", type=["xlsx", "csv"])
    if up0 is not None:
        tmp = pd.read_csv(up0) if up0.name.endswith(".csv") else pd.read_excel(up0)
        tmp.to_excel(BASE / DATA_NAME, index=False)
        st.success("Saved. Reloading...")
        st.rerun()
    st.stop()


@st.cache_data
def load_df():
    return load_data(DATA)


@st.cache_resource
def load_model():
    try:
        return joblib.load(BASE / "model.joblib")
    except Exception:  # e.g. scikit-learn version mismatch on the host: retrain (takes a few seconds)
        return fit_final(load_df())


@st.cache_resource
def eda_figures():
    d = load_df()
    stock = d[d[TARGET] == POS]; over = d[d[TARGET] != POS]
    f1, ax = plt.subplots(1, 3, figsize=(15, 4))
    d[TARGET].value_counts().plot.bar(ax=ax[0], color=[C_OVER, C_OUT]); ax[0].set_title("Class balance"); ax[0].tick_params(axis="x", rotation=0)
    ax[1].scatter(over.reorder_point, over.current_stock, s=6, alpha=.4, c=C_OVER, label="overstock")
    ax[1].scatter(stock.reorder_point, stock.current_stock, s=8, alpha=.7, c=C_OUT, label="stockout")
    lim = [d.reorder_point.min(), d.reorder_point.max()]; ax[1].plot(lim, lim, "k--", lw=1, label="stock = reorder point")
    ax[1].set_xlabel("reorder_point"); ax[1].set_ylabel("current_stock"); ax[1].legend(); ax[1].set_title("Current stock vs reorder point")
    gap = d.current_stock - d.reorder_point
    ax[2].hist(gap[d[TARGET] != POS], bins=40, alpha=.7, color=C_OVER, label="overstock")
    ax[2].hist(gap[d[TARGET] == POS], bins=40, alpha=.8, color=C_OUT, label="stockout")
    ax[2].axvline(0, color="k", ls="--", lw=1); ax[2].set_xlabel("current_stock - reorder_point"); ax[2].legend(); ax[2].set_title("Stock gap")
    plt.tight_layout()
    f2, ax = plt.subplots(1, 3, figsize=(15, 3.2))
    for a, c in zip(ax, CAT):
        (d.groupby(c)[TARGET].apply(lambda s: (s == POS).mean() * 100)).plot.bar(ax=a, color="#72b7b2")
        a.set_title(f"Stockout rate (%) by {c}"); a.set_ylim(0, 20); a.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    return f1, f2


@st.cache_resource
def model_report():
    return run_comparison(load_df())


df = load_df()
model = load_model()
st.title("📦 Stock Risk Predictor")
st.caption("Predicts whether an inventory item is at risk of **stockout** or **overstock** to support procurement and demand planning.")
tab1, tab2, tab3, tab4 = st.tabs(["Single item", "Batch prediction", "Data insights", "Model performance"])

# ---------------- Tab 1 ----------------
PRESETS = {
    "Custom (median item)": {},
    "Likely stockout": dict(current_stock=300, reorder_point=380.0),
    "Likely overstock": dict(current_stock=600, reorder_point=330.0),
}
DEFAULTS = {c: float(round(df[c].median(), 2)) for c in NUM}
DEFAULTS["current_stock"] = int(df["current_stock"].median())
for c, v in DEFAULTS.items():
    st.session_state.setdefault(f"in_{c}", v)
for c in CAT:
    st.session_state.setdefault(f"in_{c}", sorted(df[c].unique())[0])


def apply_preset():
    for k, v in PRESETS[st.session_state["preset"]].items():
        st.session_state[f"in_{k}"] = v


with tab1:
    st.selectbox("Load an example", list(PRESETS), key="preset", on_change=apply_preset)
    c1, c2, c3 = st.columns(3)
    c1.number_input("Current stock (units)", min_value=0, step=10, key="in_current_stock")
    c1.number_input("Reorder point (units)", min_value=0.0, step=5.0, key="in_reorder_point")
    c1.number_input("Avg daily demand (units/day)", min_value=0.0, step=1.0, key="in_avg_daily_demand")
    c2.number_input("Lead time (days)", min_value=0.0, step=0.5, key="in_lead_time_days")
    c2.number_input("Sales last 30 days", min_value=0.0, step=10.0, key="in_sales_last_30_days")
    c2.number_input("Stock turnover ratio", min_value=0.0, step=0.1, key="in_stock_turnover_ratio")
    c3.number_input("Forecast error (units)", step=0.5, key="in_forecast_error")
    for c, label in zip(CAT, ["Season", "Item category", "Supplier reliability"]):
        c3.selectbox(label, sorted(df[c].unique()), key=f"in_{c}")

    if st.button("Predict stock risk", type="primary"):
        row = pd.DataFrame([{c: st.session_state[f"in_{c}"] for c in NUM + CAT}])
        res = predict_df(model, row).iloc[0]
        f = add_features(row).iloc[0]
        p = float(res["stockout_probability"])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prediction", res["predicted_status"].upper())
        m2.metric("Stockout probability", f"{p*100:.1f}%")
        m3.metric("Stock gap vs reorder point", f"{f['stock_gap']:+.0f} units")
        m4.metric("Days of cover", f"{f['days_of_cover']:.1f} d", f"lead time {f['lead_time_days']:.1f} d", delta_color="off")
        st.progress(min(max(p, 0.0), 1.0), text="Stockout probability")
        if p >= 0.5:
            st.error(f"**Stockout risk.** Place an order now. Indicative order quantity: about **{res['suggested_order_qty']:.0f} units** "
                     f"(restores stock to the reorder point plus the {f['lead_time_demand']:.0f} units expected to sell during lead time). "
                     "This is a rule-of-thumb figure; adjust for MOQ, budget and supplier terms.")
        else:
            st.success(f"**Overstock.** Stock is {f['stock_gap']:.0f} units above the reorder point (about {f['days_of_cover']:.0f} days of cover). "
                       "Hold new orders; consider promotions or transfers if holding cost is high.")

# ---------------- Tab 2 ----------------
with tab2:
    st.write("Required columns: " + ", ".join(f"`{c}`" for c in NUM + CAT))
    up = st.file_uploader("Upload CSV/XLSX", type=["csv", "xlsx"])
    use_sample = st.checkbox("Or use the bundled dataset")
    data = None
    if up is not None:
        data = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
    elif use_sample:
        data = df.copy()
    if data is not None:
        for c in CAT:
            if c in data.columns:
                data[c] = data[c].astype(str).str.strip().str.lower()
        missing = [c for c in NUM + CAT if c not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            out = pd.concat([data.reset_index(drop=True), predict_df(model, data.reset_index(drop=True))], axis=1)
            out = out.sort_values("stockout_probability", ascending=False)
            n_out = int((out.predicted_status == "stockout").sum())
            a, b, c = st.columns(3)
            a.metric("Items analysed", len(out)); b.metric("Predicted stockouts", n_out); c.metric("Predicted overstock", len(out) - n_out)
            st.dataframe(out, width="stretch")
            st.download_button("Download results (CSV)", out.to_csv(index=False).encode(), "stock_risk_predictions.csv", "text/csv")

# ---------------- Tab 3 ----------------
with tab3:
    f1, f2 = eda_figures()
    st.pyplot(f1); st.pyplot(f2)
    st.subheader("Average feature values by class")
    st.dataframe(df.groupby(TARGET)[NUM].mean().T.round(2), width="stretch")

# ---------------- Tab 4 ----------------
with tab4:
    with st.spinner("Evaluating models (first run only)..."):
        r = model_report()
    rule_acc = (((df.current_stock < df.reorder_point)) == (df[TARGET] == POS)).mean()
    st.info(f"**Key finding:** in this dataset the label follows a simple rule: `stockout` exactly when `current_stock < reorder_point` "
            f"(true for {rule_acc*100:.1f}% of rows). That is why every model scores near-perfectly. On real inventory data, "
            "labels will be noisier and results lower, so validate on fresh data before relying on it.")
    st.write(f"**Selected model:** {r['best']} (chosen by 5-fold CV F1 on the stockout class)")
    st.dataframe(r["results"], width="stretch")
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(r["cm"], cmap="Blues")
    for (i, j), v in np.ndenumerate(r["cm"]):
        ax.text(j, i, v, ha="center", va="center")
    ax.set_xticks([0, 1], ["overstock", "stockout"]); ax.set_yticks([0, 1], ["overstock", "stockout"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (20% test set)")
    plt.tight_layout(); c1.pyplot(fig)
    imp = r["importance"].head(8)[::-1]
    fig2, ax2 = plt.subplots(figsize=(5, 3.6)); ax2.barh(imp.index, imp.values, color="#72b7b2"); ax2.set_title("Top feature importances")
    plt.tight_layout(); c2.pyplot(fig2)
    st.dataframe(r["report"], width="stretch")
