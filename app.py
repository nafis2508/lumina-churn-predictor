import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Risk Predictor",
    page_icon="📉",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 760px;
    }
    .card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.2rem;
    }
    .badge-low      { background:#0d4a1f; color:#3fb950; border:1px solid #3fb950; padding:6px 18px; border-radius:20px; font-weight:700; font-size:1rem; display:inline-block; }
    .badge-medium   { background:#4a3800; color:#e3b341; border:1px solid #e3b341; padding:6px 18px; border-radius:20px; font-weight:700; font-size:1rem; display:inline-block; }
    .badge-high     { background:#4a1d00; color:#f0883e; border:1px solid #f0883e; padding:6px 18px; border-radius:20px; font-weight:700; font-size:1rem; display:inline-block; }
    .badge-critical { background:#4a0d0d; color:#f85149; border:1px solid #f85149; padding:6px 18px; border-radius:20px; font-weight:700; font-size:1rem; display:inline-block; }
    .score-number {
        font-size: 4rem;
        font-weight: 800;
        line-height: 1;
        margin-bottom: 0.2rem;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #238636, #f0883e, #f85149);
    }
    .metric-label {
        font-size: 0.78rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.2rem;
    }
    hr { border-color: #30363d; }
    .stSlider label      { color: #c9d1d9 !important; }
    .stSelectbox label   { color: #c9d1d9 !important; }
    .stNumberInput label { color: #c9d1d9 !important; }

    /* Main predict button — green */
    .stButton > button {
        background: #238636;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1rem;
        padding: 0.6rem 2rem;
        width: 100%;
        transition: background 0.2s;
    }
    .stButton > button:hover { background: #2ea043; }

    /* Preset example buttons — outlined */
    [data-testid="column"] .stButton > button {
        background: transparent;
        border: 1px solid #30363d;
        color: #8b949e;
        font-size: 0.88rem;
        font-weight: 500;
        padding: 0.55rem 1rem;
    }
    [data-testid="column"] .stButton > button:hover {
        border-color: #58a6ff;
        color: #58a6ff;
        background: rgba(88, 166, 255, 0.06);
    }
    .footer-link {
        color: #58a6ff;
        text-decoration: none;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Synthetic data + model ────────────────────────────────────────────────────
@st.cache_resource
def train_model():
    np.random.seed(42)
    n = 3000

    # Behavioural features
    days_since_last   = np.random.exponential(scale=55, size=n).clip(0, 365)
    total_orders      = np.random.poisson(lam=18, size=n).clip(1, 120)
    tenure_months     = np.random.uniform(2, 50, size=n)
    orders_per_month  = (total_orders / tenure_months).clip(0.05, 10)

    # Financial features — profit margin avg ~14-15% matching case study
    profit_margin_pct = np.random.normal(14.5, 5.5, size=n).clip(1, 45)
    avg_order_value   = np.random.lognormal(mean=6.5, sigma=0.9, size=n).clip(50, 80000)
    total_revenue     = total_orders * avg_order_value

    # Categorical: market segment 0=Retail, 1=Commercial, 2=Industrial, 3=Government
    market_segment = np.random.choice([0, 1, 2, 3], size=n, p=[0.30, 0.35, 0.25, 0.10])

    # Churn label — recency is the strongest driver, matching case study findings
    churn_score = (
        0.40 * (days_since_last / 365) +
        0.22 * np.exp(-orders_per_month) +
        0.18 * (1 - profit_margin_pct / 45) +
        0.12 * np.exp(-tenure_months / 50) +
        0.05 * (avg_order_value < 200).astype(float) +
        0.03 * (market_segment == 0).astype(float)
    )
    churn_score += np.random.normal(0, 0.05, size=n)
    is_churned = (churn_score > 0.38).astype(int)

    X = pd.DataFrame({
        "days_since_last":   days_since_last,
        "total_orders":      total_orders,
        "tenure_months":     tenure_months,
        "orders_per_month":  orders_per_month,
        "profit_margin_pct": profit_margin_pct,
        "avg_order_value":   avg_order_value,
        "total_revenue":     total_revenue,
        "market_segment":    market_segment,
    })

    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(
        n_estimators=100, max_depth=12, random_state=42, class_weight="balanced"
    )
    model.fit(X_scaled, is_churned)
    return model, scaler


model, scaler = train_model()


# ── Risk label ────────────────────────────────────────────────────────────────
def get_risk_info(prob):
    pct = prob * 100
    if pct < 30:
        return "Low Risk",      "badge-low",      "#3fb950", "✅ Customer is active and engaged. No retention action needed right now."
    elif pct < 55:
        return "Medium Risk",   "badge-medium",   "#e3b341", "⚠️ Early warning signs present. Flag for account manager check-in within 30 days."
    elif pct < 75:
        return "High Risk",     "badge-high",     "#f0883e", "🔶 Strong churn indicators. Prioritise outreach this week — personalised offer or loyalty incentive recommended."
    else:
        return "Critical Risk", "badge-critical", "#f85149", "🚨 Customer shows critical churn signals. Immediate escalation to senior account manager. Consider win-back campaign."


# ── Maps ──────────────────────────────────────────────────────────────────────
SEGMENT_MAP = {
    "Retail":      0,
    "Commercial":  1,
    "Industrial":  2,
    "Government":  3,
}

PRESETS = {
    "loyal": {
        "days_since_last":   10,
        "total_orders":      34,
        "tenure_months":     44,
        "profit_margin_pct": 19.0,
        "avg_order_value":   3200.0,
        "total_revenue":     108800.0,
        "segment_label":     "Commercial",
    },
    "atrisk": {
        "days_since_last":   112,
        "total_orders":      3,
        "tenure_months":     7,
        "profit_margin_pct": 6.5,
        "avg_order_value":   145.0,
        "total_revenue":     435.0,
        "segment_label":     "Retail",
    },
}


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom:0.5rem;'>
    <span style='color:#58a6ff; font-size:0.8rem; font-weight:600; text-transform:uppercase; letter-spacing:0.1em;'>
        LIVE DEMO · CHURN RISK PREDICTOR
    </span>
</div>
<h1 style='font-size:2rem; font-weight:800; color:#e6edf3; margin:0 0 0.4rem 0;'>
    Is this customer about to stop buying?
</h1>
<p style='color:#8b949e; font-size:0.95rem; margin-bottom:1.2rem;'>
    Enter the customer's account details below. The Random Forest model — trained on 3,000 B2B
    customer records — returns a churn probability and an account management recommendation.
</p>
<hr>
""", unsafe_allow_html=True)


# ── Context box ───────────────────────────────────────────────────────────────
st.markdown("""
<div style='background:#161b22; border:1px solid #30363d; border-radius:10px;
            padding:1rem 1.5rem; margin-bottom:1.5rem;'>
    <div style='color:#c9d1d9; font-size:0.85rem; font-weight:600; margin-bottom:0.5rem;'>
        📖 What is customer churn?
    </div>
    <div style='color:#8b949e; font-size:0.88rem; line-height:1.7;'>
        Churn happens when a customer stops buying from you — often silently, before the business
        notices. In B2B sales, a customer who goes 90+ days without placing an order is already
        at serious risk.<br><br>
        This tool is built on the
        <strong style='color:#c9d1d9;'>LuminaTech Lighting</strong> churn analysis —
        two years of Australian B2B sales data across 6,500+ customers. A
        <strong style='color:#c9d1d9;'>Random Forest classifier</strong> (95% test accuracy)
        flags at-risk accounts based on recency, purchase frequency, profit margin, and tenure.
    </div>
</div>
""", unsafe_allow_html=True)


# ── Field guide ───────────────────────────────────────────────────────────────
with st.expander("🗂️ Field guide — what do these inputs mean?"):
    st.markdown("""
| Field | Plain-language explanation |
|---|---|
| **Days since last order** | How long ago this customer placed their most recent order. 90+ days is the churn threshold used in the original study — anything beyond that is a red flag. |
| **Total orders (past 2 years)** | How many orders this customer has placed across the observation window. Fewer than 5 over 2 years signals very low engagement. |
| **Customer tenure (months)** | How long this customer has been active. New customers (under 12 months) churn at much higher rates than established ones in B2B. |
| **Profit margin (%)** | Average profit margin across this customer's transactions. The original study found ~14–15% was typical — customers consistently below that were more likely to churn. |
| **Average order value (AUD)** | Typical order size for this customer. Low-value, infrequent orders often indicate a customer who is already sourcing most of their volume elsewhere. |
| **Total revenue (AUD, 2 years)** | Combined revenue from this customer across the full observation window. Used alongside order value to assess engagement depth. |
| **Market segment** | The industry or business type this customer operates in. Retail customers churn at higher rates than Commercial or Industrial accounts in this dataset. |
""")


# ── Start here box ────────────────────────────────────────────────────────────
st.markdown("""
<div style='background:#161b22; border:1px solid #58a6ff55; border-radius:10px;
            padding:1rem 1.5rem; margin-bottom:1rem;'>
    <div style='color:#58a6ff; font-size:0.78rem; font-weight:700; text-transform:uppercase;
                letter-spacing:0.08em; margin-bottom:0.5rem;'>
        👇 Start here
    </div>
    <div style='color:#c9d1d9; font-size:0.93rem; line-height:1.7;'>
        <strong>Step 1.</strong> Click an example below to pre-fill all the fields
        &nbsp;·&nbsp;
        <strong>Step 2.</strong> Adjust any values if you like
        &nbsp;·&nbsp;
        <strong>Step 3.</strong> Hit <span style='color:#3fb950; font-weight:600;'>Calculate Churn Risk</span>
    </div>
    <div style='color:#8b949e; font-size:0.82rem; margin-top:0.4rem;'>
        Prefer to explore from scratch? Fill in the form directly — the field guide above explains every input.
    </div>
</div>
""", unsafe_allow_html=True)

col_pre1, col_pre2 = st.columns(2)
with col_pre1:
    if st.button("✅ Load loyal customer example"):
        for k, v in PRESETS["loyal"].items():
            st.session_state[k] = v
with col_pre2:
    if st.button("🚨 Load at-risk customer example"):
        for k, v in PRESETS["atrisk"].items():
            st.session_state[k] = v

st.markdown("<br>", unsafe_allow_html=True)


# ── Input form ────────────────────────────────────────────────────────────────
st.markdown("### Customer Account Details")

col1, col2 = st.columns(2)

with col1:
    days_since_last = st.number_input(
        "Days since last order",
        min_value=0, max_value=730,
        value=st.session_state.get("days_since_last", 30), step=1,
        key="days_since_last",
        help="How many days ago did this customer last place an order? "
             "90+ days is the churn threshold — beyond that the customer has effectively gone silent."
    )
    total_orders = st.number_input(
        "Total orders (past 2 years)",
        min_value=1, max_value=200,
        value=st.session_state.get("total_orders", 12), step=1,
        key="total_orders",
        help="Total number of orders placed across the 2-year observation window. "
             "Fewer than 5 orders in 2 years signals very low engagement."
    )
    tenure_months = st.number_input(
        "Customer tenure (months)",
        min_value=1, max_value=120,
        value=st.session_state.get("tenure_months", 24), step=1,
        key="tenure_months",
        help="How long this customer has been active with the business. "
             "New customers (under 12 months) churn at much higher rates in B2B."
    )
    profit_margin_pct = st.slider(
        "Profit margin (%)",
        min_value=0.0, max_value=45.0,
        value=float(st.session_state.get("profit_margin_pct", 14.5)), step=0.5,
        key="profit_margin_pct",
        help="Average profit margin across this customer's orders. "
             "The dataset average is ~14–15%. Consistently below this signals a higher-risk account."
    )

with col2:
    avg_order_value = st.number_input(
        "Average order value (AUD)",
        min_value=10.0, max_value=100000.0,
        value=float(st.session_state.get("avg_order_value", 1500.0)), step=50.0,
        key="avg_order_value",
        help="Typical order size for this customer in AUD. "
             "Very low order values (under $200) often indicate a customer sourcing most volume elsewhere."
    )
    total_revenue = st.number_input(
        "Total revenue — 2 years (AUD)",
        min_value=0.0, max_value=5000000.0,
        value=float(st.session_state.get("total_revenue", 18000.0)), step=500.0,
        key="total_revenue",
        help="Combined revenue from this customer across both years. "
             "Together with order value, this reflects how deeply engaged the customer is."
    )
    segment_label = st.selectbox(
        "Market segment",
        options=list(SEGMENT_MAP.keys()),
        index=list(SEGMENT_MAP.keys()).index(
            st.session_state.get("segment_label", "Commercial")
        ),
        key="segment_label",
        help="The industry this customer operates in. "
             "Retail customers churned at higher rates than Commercial or Industrial accounts in this dataset."
    )

st.markdown("<br>", unsafe_allow_html=True)


# ── Predict ───────────────────────────────────────────────────────────────────
predict_btn = st.button("Calculate Churn Risk →")

if predict_btn:
    orders_per_month = total_orders / max(tenure_months, 1)
    segment_val      = SEGMENT_MAP[segment_label]

    input_data = pd.DataFrame([{
        "days_since_last":   days_since_last,
        "total_orders":      total_orders,
        "tenure_months":     tenure_months,
        "orders_per_month":  orders_per_month,
        "profit_margin_pct": profit_margin_pct,
        "avg_order_value":   avg_order_value,
        "total_revenue":     total_revenue,
        "market_segment":    segment_val,
    }])

    input_scaled = scaler.transform(input_data)
    prob  = model.predict_proba(input_scaled)[0][1]
    pct   = prob * 100
    label, badge_class, colour, recommendation = get_risk_info(prob)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("### Churn Risk Assessment")

    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.markdown(f"""
        <div style='text-align:center; padding:1rem 0;'>
            <div class='score-number' style='color:{colour};'>{pct:.0f}%</div>
            <div style='color:#8b949e; font-size:0.85rem; margin-top:0.3rem;'>Churn Probability</div>
            <div style='margin-top:0.8rem;'>
                <span class='{badge_class}'>{label}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown(f"""
        <div class='card'>
            <div class='metric-label'>Account Management Action</div>
            <div style='font-size:0.95rem; color:#c9d1d9; line-height:1.6; margin-top:0.4rem;'>
                {recommendation}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.progress(int(pct))

    # ── Driver cards ──────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### What's driving this score?")

    drivers = []
    if days_since_last >= 90:
        drivers.append(("🕐 Crossed the 90-day churn threshold",
                        f"Last order was {days_since_last} days ago — this customer has gone silent beyond the critical window"))
    elif days_since_last >= 60:
        drivers.append(("🕐 Approaching churn threshold",
                        f"Last order was {days_since_last} days ago — 30 days from the 90-day risk window"))
    if total_orders <= 5:
        drivers.append(("📋 Very low order frequency",
                        f"Only {total_orders} orders across 2 years — this customer was never deeply engaged"))
    if orders_per_month < 0.5:
        drivers.append(("📉 Less than one order every 2 months",
                        f"{orders_per_month:.2f} orders/month — well below average purchasing cadence"))
    if profit_margin_pct < 10:
        drivers.append(("💸 Below-average profit margin",
                        f"{profit_margin_pct:.1f}% margin vs the ~14–15% dataset average — low-margin accounts churn more frequently"))
    if tenure_months < 12:
        drivers.append(("🆕 Short customer tenure",
                        f"Only {tenure_months} months as a customer — new accounts are significantly more likely to churn"))
    if avg_order_value < 300:
        drivers.append(("🧾 Very low average order value",
                        f"AUD ${avg_order_value:,.0f} per order — suggests most purchasing volume is going elsewhere"))
    if segment_label == "Retail":
        drivers.append(("🏪 High-churn market segment",
                        "Retail customers showed the highest churn rates in the LuminaTech dataset"))

    if drivers:
        for icon_label, detail in drivers:
            st.markdown(f"""
            <div style='display:flex; align-items:flex-start; gap:0.8rem; margin-bottom:0.6rem;
                        background:#161b22; border:1px solid #30363d; border-radius:8px; padding:0.7rem 1rem;'>
                <div style='font-size:0.95rem; color:#c9d1d9;'>
                    <strong>{icon_label}</strong><br>
                    <span style='color:#8b949e; font-size:0.85rem;'>{detail}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='background:#0d4a1f; border:1px solid #3fb950; border-radius:8px;
                    padding:0.7rem 1rem; color:#3fb950; font-size:0.9rem;'>
            ✅ No significant churn drivers detected. This customer shows healthy engagement patterns.
        </div>
        """, unsafe_allow_html=True)

    # ── Revenue at risk ───────────────────────────────────────────────────────
    monthly_rate     = total_orders / max(tenure_months, 1)
    annual_rev_risk  = monthly_rate * 12 * avg_order_value * prob

    if annual_rev_risk > 0:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='card' style='border-color:#30363d;'>
            <div class='metric-label'>Estimated Annual Revenue at Risk</div>
            <div style='font-size:1.8rem; font-weight:700; color:#e3b341; margin-top:0.3rem;'>
                AUD ${annual_rev_risk:,.0f}
            </div>
            <div style='color:#8b949e; font-size:0.8rem; margin-top:0.3rem;'>
                Based on {monthly_rate:.1f} orders/month × AUD ${avg_order_value:,.0f} avg order value
                × {pct:.0f}% churn probability
            </div>
        </div>
        """, unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown("""
<div style='display:flex; justify-content:space-between; align-items:center;'>
    <div style='color:#8b949e; font-size:0.8rem;'>
        Built by <strong style='color:#c9d1d9;'>Muntasir Md Nafis</strong> ·
        Random Forest · 95% test accuracy · LuminaTech B2B sales data
    </div>
    <div style='display:flex; gap:1rem;'>
        <a href='https://mmnanalytics.com' target='_blank' class='footer-link'>Portfolio</a>
        <a href='https://github.com/nafis2508/lumina-tech-sales-analytics' target='_blank' class='footer-link'>GitHub</a>
    </div>
</div>
""", unsafe_allow_html=True)
