import streamlit as st
import pandas as pd
import joblib
import os
import io
from datetime import datetime

import plotly.graph_objects as go

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Ford Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "ford_model.pkl"))
columns = joblib.load(os.path.join(BASE_DIR, "columns.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

# ----------------------------------------------------------------------------
# STATIC REFERENCE DATA (for context only — not used by the model)
# ----------------------------------------------------------------------------
# Rough indicative UK used-market price bands per model, shown on the gauge
# purely for visual context so the user can see where the estimate sits.
MODEL_RANGES = {
    "Fiesta": (7000, 18000),
    "Focus": (8500, 20000),
    "Puma": (15000, 27000),
    "Kuga": (13000, 30000),
    "Mondeo": (9000, 22000),
}

# Indicative currency conversion rates (static, approximate — not live rates)
CURRENCY_RATES = {"GBP": 1.0, "USD": 1.27, "EUR": 1.17, "PKR": 356.0}
CURRENCY_SYMBOLS = {"GBP": "£", "USD": "$", "EUR": "€", "PKR": "₨"}

MODEL_EMOJI = {
    "Fiesta": "🏎️",
    "Focus": "🚙",
    "Puma": "🐆",
    "Kuga": "🚘",
    "Mondeo": "🚗",
}

# ----------------------------------------------------------------------------
# SESSION STATE
# ----------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# ----------------------------------------------------------------------------
# CUSTOM CSS
# ----------------------------------------------------------------------------
st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

        .stApp {
            background: radial-gradient(circle at 15% -10%, #1c2740 0%, #0c1220 45%, #05070d 100%);
            color: #e6ecf5;
        }

        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}

        /* Keep the header itself (it holds the sidebar open/close arrow) but make
           it blend into the background instead of disappearing. */
        header[data-testid="stHeader"] {
            background: transparent;
            box-shadow: none;
        }

        /* Make sure the sidebar toggle arrow stays visible on the dark theme,
           whichever internal testid this Streamlit version uses. */
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="baseButton-headerNoPadding"] {
            visibility: visible !important;
            opacity: 1 !important;
        }
        [data-testid="collapsedControl"] svg,
        [data-testid="stSidebarCollapseButton"] svg,
        header[data-testid="stHeader"] svg {
            color: #e6ecf5 !important;
            fill: #e6ecf5 !important;
        }

        /* floating glow blobs */
        .blob {
            position: fixed;
            border-radius: 50%;
            filter: blur(90px);
            opacity: 0.25;
            z-index: 0;
            pointer-events: none;
        }
        .blob1 { width: 380px; height: 380px; background: #3b82f6; top: -120px; left: -100px; }
        .blob2 { width: 420px; height: 420px; background: #8b5cf6; bottom: -160px; right: -120px; }

        .hero {
            text-align: center;
            padding: 1.6rem 1rem 1.2rem 1rem;
            position: relative;
            z-index: 1;
        }
        .hero h1 {
            font-size: 2.7rem;
            font-weight: 800;
            background: linear-gradient(90deg, #4f9dff, #6ee7ff 50%, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
        }
        .hero p { color: #9fb0c9; font-size: 1.05rem; }

        .glass-card {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 20px;
            padding: 1.8rem 2rem;
            backdrop-filter: blur(12px);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
            margin-bottom: 1.4rem;
            position: relative;
            z-index: 1;
        }

        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #7cc4ff;
            margin-bottom: 0.9rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {
            background-color: rgba(255, 255, 255, 0.06) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 12px !important;
            color: #e6ecf5 !important;
        }
        label { color: #b7c4d8 !important; font-weight: 500 !important; font-size: 0.9rem !important; }

        .stButton > button {
            width: 100%;
            background: linear-gradient(90deg, #3b82f6, #8b5cf6);
            color: white;
            font-weight: 700;
            font-size: 1.05rem;
            padding: 0.85rem 0;
            border-radius: 14px;
            border: none;
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 26px rgba(99, 102, 241, 0.6);
            color: white;
        }

        .result-card {
            text-align: center;
            padding: 1.8rem;
            border-radius: 20px;
            background: linear-gradient(135deg, rgba(59,130,246,0.18), rgba(139,92,246,0.18));
            border: 1px solid rgba(124, 196, 255, 0.35);
            margin-top: 1.2rem;
            animation: fadeIn 0.5s ease-in;
        }
        .result-card .label {
            color: #9fb0c9; font-size: 0.9rem; letter-spacing: 0.5px; text-transform: uppercase;
        }
        .result-card .price {
            font-size: 3rem; font-weight: 800;
            background: linear-gradient(90deg, #6ee7ff, #a78bfa);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            margin: 0.2rem 0;
        }
        .result-card .sub { color: #7d8ba3; font-size: 0.85rem; }

        [data-testid="stMetric"] {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px;
            padding: 0.8rem 0.6rem;
        }

        .footer-note {
            text-align: center; color: #5c6b82; font-size: 0.8rem; margin-top: 2rem;
        }

        section[data-testid="stSidebar"] {
            background: rgba(10, 14, 24, 0.9);
            border-right: 1px solid rgba(255,255,255,0.06);
        }
    </style>
    <div class="blob blob1"></div>
    <div class="blob blob2"></div>
    """,
    unsafe_allow_html=True
)

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🚗 Ford Predictor")
    st.caption("ML-powered used-car price estimator")
    st.divider()

    currency = st.selectbox("Display currency", list(CURRENCY_RATES.keys()), index=0,
                             help="Conversion rates are static approximations, not live rates.")

    st.divider()
    st.markdown("**Session stats**")
    st.metric("Predictions made", len(st.session_state.history))
    if st.session_state.history:
        avg_price = sum(h["price_gbp"] for h in st.session_state.history) / len(st.session_state.history)
        st.metric("Average estimate", f"£{avg_price:,.0f}")

    if st.button("🗑️ Clear history", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🚗 Ford Price Predictor</h1>
        <p>Get an instant, data-driven estimate of your Ford's market value</p>
    </div>
    """,
    unsafe_allow_html=True
)

tab_predict, tab_history, tab_about = st.tabs(["🔮 Predict", "📊 History", "ℹ️ About"])

# ----------------------------------------------------------------------------
# PREDICT TAB
# ----------------------------------------------------------------------------
with tab_predict:
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📋 Car Details</div>', unsafe_allow_html=True)

        model_name = st.selectbox(
            "Car Model",
            list(MODEL_RANGES.keys()),
            format_func=lambda m: f"{MODEL_EMOJI.get(m, '🚗')} {m}"
        )

        year = st.slider("Manufacturing Year", 2000, 2025, 2018,
                          help="Newer cars generally retain more value.")

        c1, c2 = st.columns(2)
        with c1:
            transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
        with c2:
            fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid"])

        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">⚙️ Performance & Usage</div>', unsafe_allow_html=True)

        mileage = st.slider("Mileage (miles)", 0, 300000, 50000, step=1000,
                             help="Higher mileage typically lowers resale value.")

        c3, c4 = st.columns(2)
        with c3:
            tax = st.number_input("Tax (£/yr)", 0, 1000, 150)
        with c4:
            mpg = st.number_input("MPG", 0.0, 100.0, 50.0)

        engine = st.slider("Engine Size (L)", 0.5, 5.0, 1.5, step=0.1)

        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    predict_clicked = st.button("🔮  Predict Price", use_container_width=True)

    if predict_clicked:
        with st.spinner("Crunching the numbers..."):
            input_df = pd.DataFrame(
                {
                    "year": [year],
                    "mileage": [mileage],
                    "tax": [tax],
                    "mpg": [mpg],
                    "engineSize": [engine],
                    "model": [model_name],
                    "transmission": [1 if transmission == "Automatic" else 0],
                    "fuelType": [fuel],
                }
            )

            input_df = pd.get_dummies(
                input_df,
                columns=["model", "transmission", "fuelType"],
                drop_first=True
            )

            input_df = input_df.reindex(columns=columns, fill_value=0)

            numeric_cols = ["year", "mileage", "tax", "mpg", "engineSize"]
            input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

            prediction = model.predict(input_df)
            price_gbp = float(prediction[0])

        # Save to session history
        st.session_state.history.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": model_name,
            "year": year,
            "mileage": mileage,
            "transmission": transmission,
            "fuel": fuel,
            "price_gbp": price_gbp,
        })

        display_price = price_gbp * CURRENCY_RATES[currency]
        symbol = CURRENCY_SYMBOLS[currency]

        st.markdown(
            f"""
            <div class="result-card">
                <div class="label">Estimated Market Price</div>
                <div class="price">{symbol}{display_price:,.0f}</div>
                <div class="sub">{MODEL_EMOJI.get(model_name, '🚗')} {model_name} · {year} · {mileage:,} mi</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Gauge chart showing where the estimate sits vs typical band for the model
        low, high = MODEL_RANGES[model_name]
        gauge_max = max(high * 1.15, price_gbp * 1.15)

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=price_gbp,
            number={"prefix": "£", "valueformat": ",.0f", "font": {"color": "#e6ecf5", "size": 32}},
            gauge={
                "axis": {"range": [0, gauge_max], "tickcolor": "#5c6b82"},
                "bar": {"color": "#6ee7ff"},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, low], "color": "rgba(255,255,255,0.05)"},
                    {"range": [low, high], "color": "rgba(139,92,246,0.35)"},
                    {"range": [high, gauge_max], "color": "rgba(255,255,255,0.05)"},
                ],
                "threshold": {
                    "line": {"color": "#f87171", "width": 3},
                    "thickness": 0.8,
                    "value": price_gbp,
                },
            },
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e6ecf5"},
            height=280,
            margin=dict(l=20, r=20, t=30, b=10),
        )
        st.caption(f"Purple band = typical market range for a {model_name} (£{low:,}–£{high:,}), shown for context only.")
        st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# HISTORY TAB
# ----------------------------------------------------------------------------
with tab_history:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Prediction History (this session)</div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.info("No predictions yet — head to the Predict tab and try one out.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        display_df = hist_df.rename(columns={
            "timestamp": "Time", "model": "Model", "year": "Year",
            "mileage": "Mileage", "transmission": "Transmission",
            "fuel": "Fuel", "price_gbp": "Estimated Price (£)"
        })
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.write("")
        st.markdown('<div class="section-title">📈 Estimates over this session</div>', unsafe_allow_html=True)
        chart_fig = go.Figure()
        chart_fig.add_trace(go.Scatter(
            y=hist_df["price_gbp"],
            x=hist_df["timestamp"],
            mode="lines+markers",
            line=dict(color="#6ee7ff", width=3),
            marker=dict(color="#a78bfa", size=8),
        ))
        chart_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e6ecf5"},
            height=280,
            margin=dict(l=20, r=20, t=20, b=20),
            yaxis_title="Price (£)",
            xaxis_title=None,
        )
        st.plotly_chart(chart_fig, use_container_width=True)

        csv_buffer = io.StringIO()
        display_df.to_csv(csv_buffer, index=False)
        st.download_button(
            "⬇️ Download history as CSV",
            data=csv_buffer.getvalue(),
            file_name="ford_price_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# ABOUT TAB
# ----------------------------------------------------------------------------
with tab_about:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">ℹ️ How it works</div>', unsafe_allow_html=True)
    st.write(
        "This app uses a trained regression model to estimate the resale price of a "
        "used Ford car based on its year, mileage, tax, MPG, engine size, model, "
        "transmission, and fuel type."
    )
    st.markdown(
        """
        **Pipeline:**
        1. Your inputs are one-hot encoded to match the model's training columns.
        2. Numeric fields are scaled using the same scaler used during training.
        3. The trained model predicts a price in GBP.
        4. The purple band on the gauge shows a rough, hand-set market range for that
           model — for visual context only, not part of the prediction itself.
        """
    )
    st.caption("Currency conversion rates are static approximations and are not live exchange rates.")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer-note">Predictions are estimates based on a trained ML model — actual resale value may vary.</div>',
    unsafe_allow_html=True
)