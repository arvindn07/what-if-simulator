import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="What-If Sales Simulator",
    page_icon="🛒",
    layout="wide"
)

# ── Load artifacts ─────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("model.pkl",        "rb") as f: model        = pickle.load(f)
    with open("scaler.pkl",       "rb") as f: scaler       = pickle.load(f)
    with open("encoders.pkl",     "rb") as f: encoders     = pickle.load(f)
    with open("feature_cols.pkl", "rb") as f: feature_cols = pickle.load(f)
    with open("metrics.pkl",      "rb") as f: metrics      = pickle.load(f)
    return model, scaler, encoders, feature_cols, metrics

MODEL, SCALER, ENCODERS, FEATURE_COLS, METRICS = load_artifacts()

def opts(col):
    return list(ENCODERS[col].classes_)

# ── Prediction ─────────────────────────────────────────────────────────────
def predict_sales(ship_mode, segment, state, region,
                  category, sub_category,
                  quantity, discount, profit, shipping_days):
    row = {
        "Ship Mode":     int(ENCODERS["Ship Mode"].transform([ship_mode])[0]),
        "Segment":       int(ENCODERS["Segment"].transform([segment])[0]),
        "State":         int(ENCODERS["State"].transform([state])[0]),
        "Region":        int(ENCODERS["Region"].transform([region])[0]),
        "Category":      int(ENCODERS["Category"].transform([category])[0]),
        "Sub-Category":  int(ENCODERS["Sub-Category"].transform([sub_category])[0]),
        "Quantity":      float(quantity),
        "Discount":      float(discount),
        "Profit":        float(profit),
        "Shipping Days": float(shipping_days),
    }
    X    = pd.DataFrame([row])[FEATURE_COLS]
    X_sc = SCALER.transform(X)
    return round(float(MODEL.predict(X_sc)[0]), 2)

# ── What-If chart ──────────────────────────────────────────────────────────
RANGES = {
    "Discount":      np.linspace(0.0, 0.8, 30),
    "Quantity":      np.arange(1, 15, dtype=float),
    "Profit":        np.linspace(-500, 500, 30),
    "Shipping Days": np.arange(0, 15, dtype=float),
}
KEY_MAP = {
    "Discount": "discount", "Quantity": "quantity",
    "Profit": "profit",     "Shipping Days": "shipping_days",
}

def make_chart(vary_param, ship_mode, segment, state, region,
               category, sub_category,
               quantity, discount, profit, shipping_days):
    x_vals = RANGES[vary_param]
    base = dict(
        ship_mode=ship_mode, segment=segment, state=state, region=region,
        category=category, sub_category=sub_category,
        quantity=quantity, discount=discount,
        profit=profit, shipping_days=shipping_days,
    )
    key = KEY_MAP[vary_param]
    y_vals = []
    for v in x_vals:
        base[key] = v
        y_vals.append(predict_sales(**base))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x_vals, y_vals, color="#4F46E5", linewidth=2.5,
            marker="o", markersize=4, markerfacecolor="#818CF8")
    ax.fill_between(x_vals, y_vals, alpha=0.10, color="#4F46E5")
    ax.set_xlabel(vary_param, fontsize=12)
    ax.set_ylabel("Predicted Sales ($)", fontsize=12)
    ax.set_title(f"How {vary_param} Affects Predicted Sales",
                 fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig

# ══════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════

st.title("🛒 What-If Sales Simulator")
st.markdown(
    f"**Model:** XGBoost &nbsp;|&nbsp; "
    f"**MAE:** ${METRICS['mae']:,.2f} &nbsp;|&nbsp; "
    f"**R²:** {METRICS['r2']:.4f}"
)
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Order Details")
    ship_mode    = st.selectbox("Ship Mode",    opts("Ship Mode"))
    segment      = st.selectbox("Segment",      opts("Segment"))
    state        = st.selectbox("State",        opts("State"))
    region       = st.selectbox("Region",       opts("Region"))
    category     = st.selectbox("Category",     opts("Category"))
    sub_category = st.selectbox("Sub-Category", opts("Sub-Category"))

with col2:
    st.subheader("🎚️ Numeric Parameters")
    quantity      = st.slider("Quantity",      1,    14,   3,   1)
    discount      = st.slider("Discount",      0.0,  0.8,  0.1, 0.05)
    profit        = st.slider("Profit ($)",    -500, 2000, 50,  10)
    shipping_days = st.slider("Shipping Days", 0,    14,   4,   1)

st.markdown("---")

# Auto-predict on every interaction
result = predict_sales(
    ship_mode, segment, state, region,
    category, sub_category,
    quantity, discount, profit, shipping_days
)
st.success(f"### 💰 Predicted Sales: **${result:,.2f}**")

# ── What-If Chart ──────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📈 What-If Chart")
st.markdown("Pick a parameter below and click Generate to see its effect on sales.")

vary_param = st.selectbox("Parameter to vary", list(RANGES.keys()))

if st.button("📊 Generate Chart", use_container_width=True):
    fig = make_chart(
        vary_param,
        ship_mode, segment, state, region,
        category, sub_category,
        quantity, discount, profit, shipping_days
    )
    st.pyplot(fig)
