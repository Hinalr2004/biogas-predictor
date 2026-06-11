"""
frontend/app.py
---------------
Streamlit-based interactive frontend for the Biogas Prediction System.
Run: streamlit run frontend/app.py
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import time

from backend.predictor import BiogasPredictor

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="BiogasAI · Prediction System",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — dark industrial aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Barlow:wght@300;400;600;700&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Barlow', sans-serif;
    color: #e8eddf;
}
.stApp {
    background: linear-gradient(135deg, #0d1117 0%, #0f1a0f 50%, #0d1117 100%);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(10,20,10,0.95);
    border-right: 1px solid rgba(74,222,128,0.15);
}
[data-testid="stSidebar"] .css-1d391kg { padding-top: 2rem; }

/* ── Headers ── */
h1, h2, h3 { font-family: 'Space Mono', monospace !important; }
h1 { color: #4ade80 !important; letter-spacing: -1px; }
h2 { color: #86efac !important; }
h3 { color: #bbf7d0 !important; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: rgba(74,222,128,0.06);
    border: 1px solid rgba(74,222,128,0.2);
    border-radius: 12px;
    padding: 16px;
    backdrop-filter: blur(4px);
}
[data-testid="metric-container"] label {
    color: #86efac !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.7rem !important;
    text-transform: uppercase;
    letter-spacing: 1px;
}
[data-testid="metric-container"] [data-testid="metric-value"] {
    color: #4ade80 !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
}

/* ── Sliders ── */
[data-testid="stSlider"] .stSlider > div > div > div {
    background: linear-gradient(90deg, #16a34a, #4ade80) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #16a34a, #15803d) !important;
    color: #f0fdf4 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    padding: 0.75rem 2rem !important;
    transition: all 0.2s !important;
    text-transform: uppercase !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #22c55e, #16a34a) !important;
    box-shadow: 0 0 20px rgba(74,222,128,0.3) !important;
    transform: translateY(-1px) !important;
}

/* ── Info/Warning boxes ── */
.stAlert { border-radius: 10px !important; }

/* ── Dividers ── */
hr { border-color: rgba(74,222,128,0.15) !important; }

/* ── Tab styling ── */
[data-baseweb="tab-list"] {
    background: rgba(74,222,128,0.05);
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
}
[data-baseweb="tab"] {
    font-family: 'Space Mono', monospace !important;
    color: #86efac !important;
    font-size: 0.75rem !important;
}
[aria-selected="true"] {
    background: rgba(74,222,128,0.15) !important;
    border-radius: 8px !important;
}

/* ── Custom result card ── */
.result-card {
    background: linear-gradient(135deg, rgba(22,163,74,0.15), rgba(74,222,128,0.05));
    border: 1px solid rgba(74,222,128,0.35);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    margin: 16px 0;
}
.result-value {
    font-family: 'Space Mono', monospace;
    font-size: 3.5rem;
    font-weight: 700;
    color: #4ade80;
    line-height: 1;
}
.result-unit {
    font-size: 1.2rem;
    color: #86efac;
    margin-top: 4px;
}
.status-badge {
    display: inline-block;
    padding: 4px 16px;
    border-radius: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-top: 12px;
}
.badge-excellent { background: rgba(74,222,128,0.2); color: #4ade80; border: 1px solid #4ade80; }
.badge-good      { background: rgba(34,197,94,0.2);  color: #22c55e; border: 1px solid #22c55e; }
.badge-fair      { background: rgba(234,179,8,0.2);  color: #eab308; border: 1px solid #eab308; }
.badge-poor      { background: rgba(239,68,68,0.2);  color: #ef4444; border: 1px solid #ef4444; }

/* ── Plotly chart backgrounds ── */
.js-plotly-plot { border-radius: 12px; overflow: hidden; }

/* ── Header banner ── */
.header-banner {
    background: linear-gradient(135deg, rgba(22,163,74,0.1), rgba(74,222,128,0.05));
    border: 1px solid rgba(74,222,128,0.2);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 24px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
@st.cache_resource
def get_predictor():
    return BiogasPredictor()

predictor = get_predictor()

# ─────────────────────────────────────────────
# SIDEBAR — Input controls
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚗️ BiogasAI")
    st.markdown("*Precision fermentation analytics*")
    st.divider()

    st.markdown("### 🎛️ Digester Parameters")

    temperature = st.slider(
        "🌡️ Temperature (°C)",
        min_value=15.0, max_value=70.0, value=38.0, step=0.5,
        help="Optimal mesophilic range: 35–42°C"
    )

    ph = st.slider(
        "⚗️ pH Level",
        min_value=4.0, max_value=10.0, value=7.0, step=0.05,
        help="Optimal range: 6.8–7.4"
    )

    waste_quantity = st.slider(
        "♻️ Waste Quantity (kg)",
        min_value=1.0, max_value=2000.0, value=200.0, step=5.0,
        help="Mass of organic feedstock loaded"
    )

    st.divider()

    # Live condition indicators
    st.markdown("### 📊 Condition Monitor")
    temp_ok = 35 <= temperature <= 42
    ph_ok   = 6.8 <= ph <= 7.4
    st.markdown(
        f"{'🟢' if temp_ok else '🟡'} Temperature: **{'Optimal' if temp_ok else 'Sub-optimal'}**"
    )
    st.markdown(
        f"{'🟢' if ph_ok else '🟡'} pH: **{'Optimal' if ph_ok else 'Sub-optimal'}**"
    )
    st.markdown(f"♻️ Load: **{waste_quantity:.0f} kg**")

    st.divider()
    predict_btn = st.button("⚡ PREDICT GAS OUTPUT", use_container_width=True)

    st.divider()
    db_status = predictor.db_healthy()
    st.markdown(
        f"{'🟢 MongoDB Connected' if db_status else '🟡 Offline Mode (In-Memory)'}"
    )

# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────
# Header
st.markdown("""
<div class="header-banner">
    <h1 style="margin:0; font-size:2rem;">⚗️ BiogasAI Prediction System</h1>
    <p style="margin:8px 0 0; color:#86efac; font-size:0.95rem;">
        Machine-learning–powered biogas yield forecasting · Real-time analytics · MongoDB-backed history
    </p>
</div>
""", unsafe_allow_html=True)

# Tabs
tab_predict, tab_history, tab_analytics, tab_about = st.tabs([
    "🔮 Prediction", "📜 History", "📈 Analytics", "ℹ️ About"
])

# ─────────── TAB 1: PREDICTION ────────────────
with tab_predict:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("### 📥 Input Summary")
        st.markdown(f"""
        | Parameter | Value | Status |
        |-----------|-------|--------|
        | Temperature | **{temperature}°C** | {'✅ Optimal' if 35<=temperature<=42 else '⚠️ Check'} |
        | pH | **{ph}** | {'✅ Optimal' if 6.8<=ph<=7.4 else '⚠️ Check'} |
        | Waste Load | **{waste_quantity} kg** | ✅ Valid |
        """)

        # Gauge chart for real-time preview
        theoretical_max = 0.45 * waste_quantity
        # Quick estimate for gauge (before full model run)
        import math
        quick_est = (
            theoretical_max
            * math.exp(-0.003 * (temperature - 38) ** 2)
            * math.exp(-0.5 * (ph - 7.0) ** 2)
        )
        gauge_pct = min((quick_est / theoretical_max) * 100, 100)

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=gauge_pct,
            title={"text": "Est. Efficiency %", "font": {"color": "#86efac", "size": 14}},
            delta={"reference": 70, "valueformat": ".1f"},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#4ade80"},
                "bar": {"color": "#4ade80"},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, 35], "color": "rgba(239,68,68,0.2)"},
                    {"range": [35, 55], "color": "rgba(234,179,8,0.2)"},
                    {"range": [55, 75], "color": "rgba(34,197,94,0.2)"},
                    {"range": [75, 100], "color": "rgba(74,222,128,0.2)"},
                ],
                "threshold": {"line": {"color": "#86efac", "width": 2}, "value": 70},
            },
            number={"suffix": "%", "font": {"color": "#4ade80", "size": 30}},
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=260,
            margin=dict(l=20, r=20, t=40, b=0),
            font={"color": "#e8eddf"},
        )
        st.plotly_chart(fig_gauge, use_container_width=True, key="gauge")

    with col_right:
        st.markdown("### 🔮 Prediction Result")

        if predict_btn or "last_result" in st.session_state:
            if predict_btn:
                with st.spinner("Running AI model …"):
                    time.sleep(0.4)  # small UX pause
                    try:
                        result = predictor.run(temperature, ph, waste_quantity)
                        st.session_state["last_result"] = result
                    except ValueError as exc:
                        st.error(f"❌ Input Error: {exc}")
                        st.stop()

            result = st.session_state.get("last_result")
            if result:
                badge_class = f"badge-{result.status}"
                st.markdown(f"""
                <div class="result-card">
                    <div style="color:#86efac; font-family:'Space Mono',monospace; font-size:0.7rem; text-transform:uppercase; letter-spacing:2px; margin-bottom:8px;">Predicted Gas Production</div>
                    <div class="result-value">{result.predicted_gas}</div>
                    <div class="result-unit">m³</div>
                    <div style="margin-top:16px;">
                        <span style="color:#86efac; font-size:0.85rem;">Efficiency: </span>
                        <span style="color:#4ade80; font-weight:700; font-size:0.85rem;">{result.efficiency_pct}%</span>
                    </div>
                    <div><span class="status-badge {badge_class}">{result.status}</span></div>
                </div>
                """, unsafe_allow_html=True)

                # Alerts
                if result.alerts:
                    st.markdown("#### ⚠️ Alerts")
                    for alert in result.alerts:
                        st.warning(alert)

                # Recommendations
                if result.recommendations:
                    st.markdown("#### 💡 Recommendations")
                    for rec in result.recommendations:
                        st.info(f"→ {rec}")

                if not result.alerts:
                    st.success("✅ All parameters are within optimal ranges!")
        else:
            st.markdown("""
            <div style="border:1px dashed rgba(74,222,128,0.3); border-radius:12px; padding:48px 24px; text-align:center; color:#4ade8077;">
                <div style="font-size:3rem;">⚡</div>
                <div style="font-family:'Space Mono',monospace; margin-top:12px;">Set parameters and click<br><strong>PREDICT GAS OUTPUT</strong></div>
            </div>
            """, unsafe_allow_html=True)

# ─────────── TAB 2: HISTORY ──────────────────
with tab_history:
    st.markdown("### 📜 Prediction History")

    history = predictor.get_history(50)

    if not history:
        st.info("No predictions recorded yet. Run your first prediction!")
    else:
        df = pd.DataFrame(history)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp", ascending=False).reset_index(drop=True)

        # Summary row
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Runs", len(df))
        c2.metric("Avg Gas (m³)", f"{df['predicted_gas'].mean():.2f}")
        c3.metric("Max Gas (m³)", f"{df['predicted_gas'].max():.2f}")
        c4.metric("Avg Efficiency", f"{df.get('efficiency_pct', pd.Series([0])).mean():.1f}%")

        st.divider()

        # Table display
        display_cols = ["timestamp", "temperature", "ph", "waste_quantity", "predicted_gas"]
        rename_map = {
            "timestamp":      "Timestamp",
            "temperature":    "Temp (°C)",
            "ph":             "pH",
            "waste_quantity": "Waste (kg)",
            "predicted_gas":  "Gas (m³)",
        }
        if "efficiency_pct" in df.columns:
            display_cols.append("efficiency_pct")
            rename_map["efficiency_pct"] = "Efficiency %"
        if "status" in df.columns:
            display_cols.append("status")
            rename_map["status"] = "Status"

        display_df = df[display_cols].rename(columns=rename_map)
        display_df["Timestamp"] = display_df["Timestamp"].dt.strftime("%Y-%m-%d %H:%M")

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

        # Download button
        csv = display_df.to_csv(index=False)
        st.download_button(
            "⬇️ Export as CSV",
            data=csv,
            file_name=f"biogas_history_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )

# ─────────── TAB 3: ANALYTICS ────────────────
with tab_analytics:
    st.markdown("### 📈 Trend Analytics")

    history = predictor.get_history(100)
    if len(history) < 3:
        st.info("Run at least 3 predictions to see analytics.")
    else:
        df = pd.DataFrame(history)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        # ── Chart 1: Gas over time ────────────
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=df["timestamp"], y=df["predicted_gas"],
            mode="lines+markers",
            name="Gas Production (m³)",
            line=dict(color="#4ade80", width=2),
            marker=dict(size=6, color="#4ade80"),
            fill="tozeroy",
            fillcolor="rgba(74,222,128,0.08)",
        ))
        # Rolling average
        df["rolling_avg"] = df["predicted_gas"].rolling(window=5, min_periods=1).mean()
        fig1.add_trace(go.Scatter(
            x=df["timestamp"], y=df["rolling_avg"],
            mode="lines", name="5-run Avg",
            line=dict(color="#86efac", width=1.5, dash="dot"),
        ))
        fig1.update_layout(
            title="Gas Production Over Time",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,17,23,0.8)",
            font=dict(color="#e8eddf"),
            xaxis=dict(gridcolor="rgba(74,222,128,0.1)", title="Date"),
            yaxis=dict(gridcolor="rgba(74,222,128,0.1)", title="m³"),
            legend=dict(bgcolor="rgba(0,0,0,0.4)"),
            height=320,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig1, use_container_width=True)

        col_a, col_b = st.columns(2)

        # ── Chart 2: Temp vs Gas scatter ──────
        with col_a:
            fig2 = px.scatter(
                df, x="temperature", y="predicted_gas",
                color="predicted_gas",
                color_continuous_scale=[[0, "#ef4444"], [0.5, "#eab308"], [1, "#4ade80"]],
                labels={"temperature": "Temperature (°C)", "predicted_gas": "Gas (m³)"},
                title="Temperature vs Gas Production",
                height=300,
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,17,23,0.8)",
                font=dict(color="#e8eddf"),
                xaxis=dict(gridcolor="rgba(74,222,128,0.1)"),
                yaxis=dict(gridcolor="rgba(74,222,128,0.1)"),
                coloraxis_showscale=False,
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig2, use_container_width=True)

        # ── Chart 3: pH vs Gas scatter ────────
        with col_b:
            fig3 = px.scatter(
                df, x="ph", y="predicted_gas",
                color="predicted_gas",
                color_continuous_scale=[[0, "#ef4444"], [0.5, "#eab308"], [1, "#4ade80"]],
                labels={"ph": "pH Level", "predicted_gas": "Gas (m³)"},
                title="pH vs Gas Production",
                height=300,
            )
            fig3.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,17,23,0.8)",
                font=dict(color="#e8eddf"),
                xaxis=dict(gridcolor="rgba(74,222,128,0.1)"),
                yaxis=dict(gridcolor="rgba(74,222,128,0.1)"),
                coloraxis_showscale=False,
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig3, use_container_width=True)

        # ── Chart 4: Status distribution ──────
        if "status" in df.columns:
            status_counts = df["status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]
            color_map = {"excellent": "#4ade80", "good": "#22c55e", "fair": "#eab308", "poor": "#ef4444"}
            fig4 = px.bar(
                status_counts, x="Status", y="Count",
                color="Status",
                color_discrete_map=color_map,
                title="Prediction Status Distribution",
                height=280,
            )
            fig4.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,17,23,0.8)",
                font=dict(color="#e8eddf"),
                xaxis=dict(gridcolor="rgba(74,222,128,0.1)"),
                yaxis=dict(gridcolor="rgba(74,222,128,0.1)"),
                showlegend=False,
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig4, use_container_width=True)

# ─────────── TAB 4: ABOUT ────────────────────
with tab_about:
    st.markdown("### ℹ️ About BiogasAI")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        #### 🧠 ML Model
        - **Algorithm**: Gradient Boosting Regressor
        - **Features**: Temperature, pH, Waste Quantity
        - **Target**: Biogas Production (m³)
        - **Training**: 200-sample physics-inspired dataset
        - **Validation**: 5-fold cross-validation

        #### 🏗️ Architecture
        ```
        biogas_predictor/
        ├── frontend/   → Streamlit UI
        ├── backend/    → Predictor + FastAPI
        ├── models/     → ML model + scaler
        └── database/   → MongoDB / In-Memory
        ```
        """)
    with col2:
        st.markdown("""
        #### 📊 Optimal Parameters
        | Parameter | Optimal Range |
        |-----------|--------------|
        | Temperature | 35–42°C |
        | pH | 6.8–7.4 |
        | HRT | 20–30 days |

        #### 🔢 Status Thresholds
        | Status | Efficiency |
        |--------|-----------|
        | 🟢 Excellent | ≥ 75% |
        | 🟡 Good | 55–75% |
        | 🟠 Fair | 35–55% |
        | 🔴 Poor | < 35% |
        """)

    st.divider()
    st.markdown("""
    #### 🚀 Quick Start
    ```bash
    # 1. Install dependencies
    pip install -r requirements.txt

    # 2. (Optional) Set MongoDB URI
    export MONGO_URI="mongodb+srv://user:pass@cluster.mongodb.net/"

    # 3. Train model
    python models/train_model.py

    # 4. Launch frontend
    streamlit run frontend/app.py

    # 5. (Optional) Launch FastAPI
    uvicorn backend.api:app --reload
    ```
    """)
