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


DATASET_SLUG = "isaaclopgu/cryptocurrency-historical-prices-top-100-2025" 
CSV_FILENAME = "Crypto_historical_data.csv"

@st.cache_data(ttl=3600) # Cache for 1 hour to avoid re-downloading constantly
def load_data():
    # Attempt to use Secrets for Kaggle Env Vars
    if "KAGGLE_USERNAME" in st.secrets:
        os.environ['KAGGLE_USERNAME'] = st.secrets["KAGGLE_USERNAME"]
        os.environ['KAGGLE_KEY'] = st.secrets["KAGGLE_KEY"]
    
    try:
        # Check if file exists locally first
        if os.path.exists(CSV_FILENAME):
            df = pd.read_csv(CSV_FILENAME)
        else:
            api = KaggleApi()
            api.authenticate()
            api.dataset_download_files(DATASET_SLUG, path='.', unzip=True)
            df = pd.read_csv(CSV_FILENAME)
            
        df['Date'] = pd.to_datetime(df['Date'], utc=True)
        return df

    except Exception as e:
        # Fallback to local file if API fails
        if os.path.exists(CSV_FILENAME):
            df = pd.read_csv(CSV_FILENAME)
            df['Date'] = pd.to_datetime(df['Date'], utc=True)
            return df
        else:
            st.error(f"Error loading data: {e}")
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
# 5. CHATBOT FUNCTIONALITY (NEW)
# ==========================================
def init_gemini():
    # Check for API Key in Secrets
    if "GEMINI_API_KEY" in st.secrets:
        genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
        return True
    else:
        st.warning("⚠️ Gemini API Key not found. Please add 'GEMINI_API_KEY' to your Streamlit secrets to enable the chatbot.")
        return False

def run_chatbot():
    st.header("🤖 Crypto Bot Helper")
    st.caption("Ask questions about Blockchain, Coins, or Trading concepts.")

    # Initialize Chat History
    if "messages" not in st.session_state:
        st.session_state.messages = []
        # Add a welcome message
        st.session_state.messages.append({
            "role": "assistant", 
            "content": "Hello! I am your AI Crypto Assistant. Ask me about Bitcoin, Ethereum, or how indicators like RSI work!"
        })

    # Display Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User Input
    if prompt := st.chat_input("Ask a question (e.g., 'What is Bollinger Band?')..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate Response
        if init_gemini():
            try:
                model = genai.GenerativeModel('gemini-1.5-flash')
                
                # System Prompt to keep the bot focused
                system_instruction = "You are a helpful Cryptocurrency Expert. Keep answers concise and educational. Do not give specific financial advice (e.g. 'Buy this coin now'). Explain concepts, technology, and market mechanics."
                
                full_prompt = f"{system_instruction}\n\nUser Question: {prompt}"
                
                with st.spinner("Thinking..."):
                    response = model.generate_content(full_prompt)
                    bot_reply = response.text
                
                # Display Assistant Response
                with st.chat_message("assistant"):
                    st.markdown(bot_reply)
                
                st.session_state.messages.append({"role": "assistant", "content": bot_reply})
            except Exception as e:
                st.error(f"Gemini API Error: {e}")

# ==========================================
# 6. MAIN APP LAYOUT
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
    
        # --- TABS LAYOUT (Prediction vs Chatbot) ---
    tab1, tab2 = st.tabs(["📊 Price Prediction", "💬 AI Chatbot"])

    # === TAB 1: PREDICTION DASHBOARD ===
    with tab1:
        st.markdown(f"### Analysis for **{selected_coin}**")
        
        with st.spinner("Running XGBoost Model..."):
            coin_df = data[data['ticker'] == selected_coin].copy()
            coin_df = add_technical_indicators(coin_df)
            
            last_row = coin_df.iloc[[-1]].copy()
            last_date = pd.to_datetime(last_row['Date'].iloc[0]) 
            current_price = last_row['Close'].iloc[0]
            current_rsi = last_row['RSI'].iloc[0]
            
            target_col = f'Target_{horizon_days}d'
            coin_df[target_col] = coin_df['Close'].shift(-horizon_days)
            train_df = coin_df.dropna(subset=[target_col, 'RSI', 'Lag_15'])
            
            features = ['Close', 'Volume', 'MA_7', 'MA_30', 'RSI', 'Upper_Band', 'Lag_1', 'Lag_7', 'Lag_15']
            
            if len(train_df) > 50:
                X = train_df[features]
                y = train_df[target_col]
                
                model = xgb.XGBRegressor(
                    n_estimators=100, learning_rate=0.05, max_depth=5, 
                    objective='reg:squarederror', n_jobs=-1, random_state=42
                )
                model.fit(X, y)
                
                if not last_row[features].isnull().values.any():
                    future_price = model.predict(last_row[features])[0]
                    pct_change = ((future_price - current_price) / current_price) * 100
                    recommendation, color = get_recommendation(pct_change, current_rsi)
                    
                    # Metrics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1: st.metric("Current Price", f"${current_price:,.4f}")
                    with col2: st.metric("Predicted Price", f"${future_price:,.4f}", delta=f"{pct_change:.2f}%")
                    with col3: st.metric("RSI", f"{current_rsi:.1f}", delta="High" if current_rsi > 70 else "Low" if current_rsi < 30 else "Neutral", delta_color="inverse")
                    with col4: 
                        st.markdown(f"""
                        <div style="background-color: {color}; padding: 10px; border-radius: 5px; text-align: center; color: white;">
                            <strong>{recommendation}</strong>
                        </div>""", unsafe_allow_html=True)
                    
                    # Plot
                    st.divider()
                    plot_df = coin_df.tail(90)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Close'], mode='lines', name='Historical', line=dict(color='#00CC96')))
                    future_date = last_date + timedelta(days=horizon_days)
                    fig.add_trace(go.Scatter(
                        x=[last_date, future_date], y=[current_price, future_price],
                        mode='lines+markers+text', name='Forecast',
                        text=["", f"${future_price:,.2f}"], textposition="top center",
                        line=dict(color='#EF553B', width=3, dash='dash')
                    ))
                    fig.update_layout(height=450, template="plotly_dark", title=f"{selected_coin} Price Trajectory")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error("Insufficient data for recent prediction.")
            else:
                st.error("Not enough historical data to train model.")

    # === TAB 2: CHATBOT ===
    with tab2:
        run_chatbot()

if __name__ == "__main__":
    main()
