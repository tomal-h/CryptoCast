import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import plotly.graph_objects as go
from datetime import timedelta
import os

# ---------------------------------------------------------
# IMPORT KAGGLE API
# ---------------------------------------------------------
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
except ImportError:
    st.error("Kaggle library not found. Please run: pip install kaggle")


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="CryptoCast",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for specific styling
st.markdown("""
<style>
    .metric-card {
        background-color: #0e1117;
        border: 1px solid #303030;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .stMetric {
        text-align: center;
    }
    .big-font {
        font-size: 24px !important;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. AUTOMATED DATA LOADING (KAGGLE API)
# ==========================================
# TODO: REPLACE THIS WITH THE EXACT DATASET SLUG FROM THE KAGGLE URL
# Example: "sudalairajkumar/cryptocurrencypricehistory"
DATASET_SLUG = "isaaclopgu/cryptocurrency-historical-prices-top-100-2025" 
CSV_FILENAME = "Crypto_historical_data.csv"

@st.cache_data(ttl=3600) # Cache for 1 hour to avoid re-downloading constantly
def load_data():
    """
    Authenticates with Kaggle, downloads the latest dataset, unzips it, and loads it.
    """
    try:
        # Initialize API
        api = KaggleApi()
        api.authenticate()
        
        # Download files to current directory
        # quiet=True suppresses the progress bar in the terminal
        api.dataset_download_files(DATASET_SLUG, path='.', unzip=True)
        
        if os.path.exists(CSV_FILENAME):
            df = pd.read_csv(CSV_FILENAME)
            # Ensure proper Date formatting
            df['Date'] = pd.to_datetime(df['Date'], utc=True)
            return df
        else:
            st.error(f"❌ File '{CSV_FILENAME}' not found in the downloaded dataset.")
            return None

    except Exception as e:
        st.error(f"⚠️ Error downloading from Kaggle: {e}")
        st.info("Did you place 'kaggle.json' in your C:\\Users\\User\\.kaggle\\ folder?")
        # Fallback: Try to load local file if download failed
        if os.path.exists(CSV_FILENAME):
            st.warning("Loading local backup file instead.")
            df = pd.read_csv(CSV_FILENAME)
            df['Date'] = pd.to_datetime(df['Date'], utc=True)
            return df
        return None
    
    
@st.cache_data
def get_top_coins(df, n=10):
    """
    Returns the top N coins by total volume.
    """
    volume_ranking = df.groupby('ticker')['Volume'].sum().sort_values(ascending=False)
    return volume_ranking.head(n).index.tolist()

# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================
def compute_rsi(series, period=14):
    delta = series.diff(1)
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def add_technical_indicators(df_coin):
    """
    Adds RSI, Bollinger Bands, and Lags to a single coin's dataframe.
    """
    df_coin = df_coin.sort_values('Date').copy()
    
    # Trend: Moving Averages
    df_coin['MA_7'] = df_coin['Close'].rolling(window=7).mean()
    df_coin['MA_30'] = df_coin['Close'].rolling(window=30).mean()
    
    # Volatility: Bollinger Bands
    df_coin['STD_20'] = df_coin['Close'].rolling(window=20).std()
    df_coin['Upper_Band'] = df_coin['MA_30'] + (df_coin['STD_20'] * 2)
    df_coin['Lower_Band'] = df_coin['MA_30'] - (df_coin['STD_20'] * 2)
    
    # Momentum: RSI
    df_coin['RSI'] = compute_rsi(df_coin['Close'])
    
    # Autoregression: Lags
    for lag in [1, 2, 3, 7, 15]:
        df_coin[f'Lag_{lag}'] = df_coin['Close'].shift(lag)
        
    return df_coin

# ==========================================
# 4. RECOMMENDATION LOGIC
# ==========================================
def get_recommendation(pct_change, rsi):
    """
    Generates a Buy/Sell signal based on Forecast % and current RSI.
    """
    if pct_change >= 5:
        if rsi < 70: return "🚀 STRONG BUY", "green"
        else: return "⚠️ BUY (High Risk)", "orange" # Price up, but RSI high
        
    elif pct_change >= 1:
        if rsi < 30: return "✅ BUY (Oversold)", "green"
        else: return "📈 ACCUMULATE", "blue"
        
    elif pct_change <= -5:
        return "🛑 STRONG SELL", "red"
        
    elif pct_change <= -1:
        if rsi > 70: return "🔻 SELL (Overbought)", "red"
        else: return "📉 REDUCE", "orange"
        
    else:
        return "⏸️ HOLD", "gray"

# ==========================================
# 5. MAIN APP LAYOUT
# ==========================================
def main():
    st.title("🔮 CryptoCast")
    st.markdown("Powered by **XGBoost** & **Technical Analysis**")
    
    # --- Sidebar Controls ---
    st.sidebar.header("⚙️ Configuration")
    
    # Load Data
    data = load_data()
    
    if data is None:
        st.error("❌ 'Crypto_historical_data.csv' not found. Please place the file in the same directory.")
        return

    # 1. Coin Selection
    top_coins = get_top_coins(data)
    selected_coin = st.sidebar.selectbox("Select Coin", top_coins)
    
    # 2. Horizon Selection
    horizon_options = {
        "1 Day": 1,
        "3 Days": 3,
        "7 Days": 7,
        "15 Days": 15
    }
    selected_horizon_label = st.sidebar.selectbox("Prediction Horizon", list(horizon_options.keys()))
    horizon_days = horizon_options[selected_horizon_label]
    
    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Note:** This tool uses Machine Learning to forecast prices. "
        "Crypto markets are highly volatile. Never invest more than you can lose."
    )

    # --- Main Analysis Area ---
    
    # Prepare Data for Selected Coin
    with st.spinner(f"Analyzing {selected_coin}..."):
        coin_df = data[data['ticker'] == selected_coin].copy()
        coin_df = add_technical_indicators(coin_df)
        
        # Get latest data point (Today)
        last_row = coin_df.iloc[[-1]].copy()
        
        # --- THE FIX IS HERE ---
        # We force conversion to 'pd.Timestamp' to ensure it acts like a Date object, not a number
        last_date = pd.to_datetime(last_row['Date'].iloc[0]) 
        current_price = last_row['Close'].iloc[0]
        current_rsi = last_row['RSI'].iloc[0]
        
        # Create Training Data for the specific Horizon
        target_col = f'Target_{horizon_days}d'
        coin_df[target_col] = coin_df['Close'].shift(-horizon_days)
        
        # Filter valid data for training
        train_df = coin_df.dropna(subset=[target_col, 'RSI', 'Lag_15'])
        
        features = ['Close', 'Volume', 'MA_7', 'MA_30', 'RSI', 'Upper_Band', 'Lag_1', 'Lag_7', 'Lag_15']
        X = train_df[features]
        y = train_df[target_col]
        
        # Train XGBoost Model
        model = xgb.XGBRegressor(
            n_estimators=100, 
            learning_rate=0.05, 
            max_depth=5, 
            objective='reg:squarederror',
            n_jobs=-1
        )
        model.fit(X, y)
        
        # Predict Future
        if not last_row[features].isnull().values.any():
            future_price = model.predict(last_row[features])[0]
            pct_change = ((future_price - current_price) / current_price) * 100
        else:
            st.error("Not enough recent data to generate features (NaN values).")
            return

        # Get Recommendation
        recommendation, color = get_recommendation(pct_change, current_rsi)

    # --- Display Results ---
    
    # Top Row: Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Current Price", f"${current_price:,.4f}")
    with col2:
        st.metric("Predicted Price", f"${future_price:,.4f}", delta=f"{pct_change:.2f}%")
    with col3:
        st.metric("RSI (Momentum)", f"{current_rsi:.1f}", delta="Overbought" if current_rsi > 70 else "Oversold" if current_rsi < 30 else "Neutral", delta_color="inverse")
    with col4:
        st.markdown(f"""
        <div style="background-color: {color}; padding: 10px; border-radius: 5px; text-align: center; color: white;">
            <strong>Recommendation</strong><br><span style="font-size: 18px;">{recommendation}</span>
        </div>
        """, unsafe_allow_html=True)

    # --- Visualization ---
    st.divider()
    st.subheader(f"📊 Price Trajectory: {selected_coin}")
    
    # Filter for plotting (Last 90 days for clarity)
    plot_df = coin_df.tail(90)
    
    fig = go.Figure()
    
    # 1. Historical Prices
    fig.add_trace(go.Scatter(
        x=plot_df['Date'], 
        y=plot_df['Close'],
        mode='lines',
        name='Historical Price',
        line=dict(color='#00CC96')
    ))
    
    # 2. Prediction Point
    future_date = last_date + timedelta(days=horizon_days)
    
    # Draw a line from today to future
    fig.add_trace(go.Scatter(
        x=[last_date, future_date],
        y=[current_price, future_price],
        mode='lines+markers+text',
        name='AI Forecast',
        text=["", f"${future_price:,.2f}"],
        textposition="top center",
        line=dict(color='#EF553B', width=3, dash='dash'),
        marker=dict(size=10)
    ))

    fig.update_layout(
        height=500,
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        template="plotly_dark",
        hovermode="x unified"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # --- Detailed Analysis Expander ---
    with st.expander("🔎 View Technical Details & Feature Importance"):
        col_a, col_b = st.columns(2)
        
        with col_a:
            st.write("**Feature Importance (What drove the prediction?)**")
            # Plot Feature Importance
            importance_df = pd.DataFrame({
                'Feature': features,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=True)
            
            fig_imp = go.Figure(go.Bar(
                x=importance_df['Importance'],
                y=importance_df['Feature'],
                orientation='h',
                marker_color='#636EFA'
            ))
            fig_imp.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig_imp, use_container_width=True)
            
        with col_b:
            st.write("**Recent Data & Indicators**")
            st.dataframe(
                coin_df[['Date', 'Close', 'RSI', 'Upper_Band', 'Lower_Band']].tail(5).style.format({
                    'Close': '${:.4f}',
                    'RSI': '{:.1f}',
                    'Upper_Band': '${:.4f}',
                    'Lower_Band': '${:.4f}'
                }),
                hide_index=True
            )

    st.warning("⚠️ **Disclaimer:** This application is for educational purposes only. Cryptocurrency trading involves substantial risk of loss and is not suitable for every investor. The valuation of cryptocurrencies may fluctuate. Invest only what you can afford to lose.")

if __name__ == "__main__":
    main()