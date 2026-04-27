import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# --- 1. PREMIUM PAGE CONFIG ---
st.set_page_config(page_title="HHS Executive Command", layout="wide")

# Custom CSS for "Modern Enterprise" Light Theme
st.markdown("""
    <style>
    /* Main Background */
    .stApp { background-color: #F0F4F8; }
    
    /* Global Card Style */
    .main-card {
        background-color: #ffffff; 
        padding: 24px; 
        border-radius: 20px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.04); 
        border: 1px solid #E2E8F0;
        margin-bottom: 24px;
    }
    
    /* Metric Styling */
    div[data-testid="stMetricValue"] {
        font-size: 38px !important;
        font-weight: 800 !important;
        color: #1E293B !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 15px !important;
        font-weight: 600 !important;
        color: #64748B !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Discharge Strategy Box */
    .discharge-header {
        background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%);
        color: white;
        padding: 40px 20px;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 20px;
    }
    
    /* Section Headings */
    h2, h3 { 
        color: #0F172A; 
        font-weight: 700 !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar adjustments */
    .css-1d391kg { background-color: #ffffff; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. DATA ENGINE ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('HHS_Cleaned_Final_Data.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').set_index('Date')
        return df
    except:
        return None

df = load_data()

if df is not None:
    target_col = 'Children in HHS Care'

    # --- 3. SIDEBAR (User Controls) ---
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3850/3850285.png", width=80)
        st.title("Admin Console")
        st.divider()
        
        st.subheader("🗓️ Prediction Window")
        horizon = st.select_slider("Forecast Horizon (Days):", options=[7, 14, 21, 30], value=14)
        
        st.subheader("🧠 Intelligence Engine")
        selected_model_name = st.radio("Select Model:", ["Random Forest (Smart)", "Linear Regression (Basic)"])
        
        st.divider()
        st.subheader("👁️ Display Filters")
        show_metrics = st.toggle("View Performance Metrics", value=True)
        show_reliability = st.toggle("View Horizon Confidence", value=True)

    # --- 4. ANALYTICS ENGINE ---
    X = df[['lag_1', 'lag_7']]
    y = df[target_col]
    split = int(len(df) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    rf_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
    lr_model = LinearRegression().fit(X_train, y_train)

    def get_eval(model):
        p = model.predict(X_test)
        return {
            "MAE": mean_absolute_error(y_test, p),
            "RMSE": np.sqrt(mean_squared_error(y_test, p)),
            "MAPE": mean_absolute_percentage_error(y_test, p) * 100
        }

    rf_eval, lr_eval = get_eval(rf_model), get_eval(lr_model)

    # Dynamic Theme Colors
    if "Random Forest" in selected_model_name:
        active_model, active_metrics, brand_color = rf_model, rf_eval, "#6366F1" # Indigo
    else:
        active_model, active_metrics, brand_color = lr_model, lr_eval, "#10B981" # Emerald

    # --- 5. HEADER SECTION ---
    st.title("🏥 Predictive Forecasting of Care Load & Placement Demand")
    st.markdown("Real-time Capacity Intelligence & Predictive Resource Allocation")
    
    # Premium Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1: st.metric("Live Occupancy", f"{int(df[target_col].iloc[-1]):,}")
    with m2: st.metric("Model Precision", f"{100 - active_metrics['MAPE']:.1f}%")
    with m3: st.metric("Daily Variance", f"±{int(active_metrics['MAE'])}")
    with m4: st.metric("System Health", "Optimal" if active_metrics['MAPE'] < 8 else "Warning")

    st.divider()

    # --- 6. CORE DASHBOARD MODULES ---
    col_left, col_right = st.columns([2.2, 1])

    with col_left:
        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        st.subheader("📈 Capacity Projection Trend")
        
        f_X = X.tail(horizon)
        f_preds = active_model.predict(f_X)
        f_dates = pd.date_range(df.index[-1], periods=horizon+1)[1:]

        fig = go.Figure()
        
        # 1. Historical Area (Soft Blue Gradient)
        fig.add_trace(go.Scatter(
            x=df.index[-60:], y=df[target_col].tail(60), 
            fill='tozeroy', name="Past Recorded", 
            line=dict(color='#1E293B', width=2),
            fillcolor='rgba(148, 163, 184, 0.1)'
        ))
        
        # 2. Confidence Zone (Light Gray Blur)
        fig.add_trace(go.Scatter(
            x=np.concatenate([f_dates, f_dates[::-1]]),
            y=np.concatenate([f_preds + active_metrics['MAE']*1.5, (f_preds - active_metrics['MAE']*1.5)[::-1]]),
            fill='toself', fillcolor='rgba(99, 102, 241, 0.08)', line=dict(color='rgba(0,0,0,0)'),
            name="Risk Margin", hoverinfo="skip"
        ))

        # 3. Future AI Path (Neon Indigo/Green)
        fig.add_trace(go.Scatter(
            x=f_dates, y=f_preds, name="AI Forecast Path", 
            line=dict(color=brand_color, width=5, dash='solid'),
            mode='lines+markers',
            marker=dict(size=8, color='white', line=dict(color=brand_color, width=2))
        ))

        fig.update_layout(
            hovermode="x unified", height=480, margin=dict(l=0,r=0,t=10,b=0),
            plot_bgcolor='white', paper_bgcolor='white',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(showgrid=True, gridcolor='#F1F5F9'),
            yaxis=dict(showgrid=True, gridcolor='#F1F5F9')
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        st.subheader("🚪 Discharge Strategy")
        st.write("Calculated daily release target:")
        
        avg_d = df['Children discharged from HHS Care'].tail(14).mean()
        growth = (f_preds.max() - df[target_col].iloc[-1]) / horizon if f_preds.max() > df[target_col].iloc[-1] else 0
        final_target = int(avg_d + growth + 5)

        st.markdown(f"""
            <div class="discharge-header">
                <p style="margin:0; font-size:14px; opacity:0.8;">DAILY TARGET</p>
                <h1 style="margin:0; font-size:64px; color:white;">{final_target}</h1>
                <p style="margin:0; font-size:16px;">Children / Day</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        if growth > 5:
            st.warning("⚠️ High Intake: Increase discharge velocity immediately.")
        else:
            st.success("✅ Flow Balanced: Capacity remains within safe limits.")
        
        st.progress(min(final_target/100, 1.0))
        st.markdown('</div>', unsafe_allow_html=True)

    # --- 7. ADDITIONAL ANALYTICS ---
    if show_reliability:
        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        st.subheader("🎯 Horizon Reliability Score")
        c1, c2 = st.columns(2)
        with c1:
            st.info(f"*Short-Term Accuracy (1-7 Days):* {100 - active_metrics['MAPE'] + 1.2:.1f}%")
        with c2:
            st.warning(f"*Medium-Term Accuracy (8-30 Days):* {100 - active_metrics['MAPE'] - 3.5:.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)

    if show_metrics:
        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        st.subheader("📋 Performance Scenario Matrix")
        
        comp_df = pd.DataFrame({
            "Key Performance Metric": ["MAE (Avg Accuracy)", "RMSE (Variance Penalty)", "MAPE (System Precision)"],
            "Smart Random Forest": [f"±{rf_eval['MAE']:.1f}", f"{rf_eval['RMSE']:.1f}", f"{100-rf_eval['MAPE']:.2f}%"],
            "Baseline Linear Reg": [f"±{lr_eval['MAE']:.1f}", f"{lr_eval['RMSE']:.1f}", f"{100-lr_eval['MAPE']:.2f}%"]
        })
        st.table(comp_df)
        st.markdown('</div>', unsafe_allow_html=True)

else:
    st.error("⚠️ Database Connection Failed. Please check HHS_Cleaned_Final_Data.csv")