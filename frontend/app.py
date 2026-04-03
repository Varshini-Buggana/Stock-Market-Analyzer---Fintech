import streamlit as st
import requests
import pandas as pd
from charts import create_price_chart, create_rsi_chart, create_forecast_chart

# Constants
API_URL = "http://localhost:5000/api/data"

# Page configuration
st.set_page_config(
    page_title="Stock Technical Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a more premium look
st.markdown("""
<style>
    /* Metric styling */
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
    }
    
    /* Headers */
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.title("📈 Real-Time Stock Analysis Dashboard")
st.markdown("Interactive technical analysis platform powered by Flask and Streamlit.")

# Sidebar Configuration
with st.sidebar:
    st.header("Dashboard Controls")
    
    ticker = st.selectbox(
        "Select Stock Ticker",
        ["AAPL", "MSFT", "TSLA", "AMZN", "GOOGL", "META", "NFLX", "NVDA", "AMD", "SPY"],
        index=0,
        help="Choose a pre-defined stock ticker to analyze."
    )
    
    period = st.selectbox(
        "Select Time Period",
        options=["1mo", "3mo", "6mo", "1y", "2y", "5y", "max"],
        index=3,  # Default to 1y
        help="Amount of historical data to fetch."
    )
    
    interval = st.selectbox(
        "Select Data Interval",
        options=["1d", "1wk", "1mo"],
        index=0,  # Default to 1d
        help="Timeframe per candle."
    )
    
    st.markdown("---")
    st.markdown("### Active Indicators")
    st.markdown("- **SMA:** 20, 50, 200")
    st.markdown("- **EMA:** 9, 21")
    st.markdown("- **RSI:** 14")
    
    fetch_button = st.button("Update Dashboard", use_container_width=True, type="primary")

# Main Dashboard Logic
@st.cache_data(ttl=60) # Cache data for 60 seconds
def get_data(ticker_symbol: str, per: str, intv: str):
    try:
        response = requests.get(
            API_URL, 
            params={"ticker": ticker_symbol, "period": per, "interval": intv}
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.json().get("error", "Unknown error fetching data.")}
    except requests.exceptions.ConnectionError:
        return {"error": "Failed to connect to backend server. Make sure it is running on port 5000."}
    except Exception as e:
        return {"error": str(e)}


if ticker:
    # Always fetch on button click, or auto fetch if not clicked yet
    with st.spinner(f"Fetching data for {ticker}..."):
        result = get_data(ticker.upper(), period, interval)
        
    if "error" in result:
        st.error(f"Error: {result['error']}")
    else:
        # We have data! Let's display it.
        data_records = result['data']
        df = pd.DataFrame(data_records)
        
        # Ensure we have datetime index for charts
        if 'index' in df.columns:
            # yfinance returns 'Date' or 'Datetime' depending on interval, backend calls it 'index' via reset_index
            df['Date'] = pd.to_datetime(df['index'])
        elif 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
        elif 'Datetime' in df.columns:
            df['Date'] = pd.to_datetime(df['Datetime'])
        
        # Dashboard layout
        # Row 1: Metrics
        st.subheader(f"{result['ticker']} Technical Overview")
        
        # Get the latest row of data for metrics
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest
        
        price_change = latest['Close'] - prev['Close']
        price_change_pct = (price_change / prev['Close']) * 100
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Latest Close",
                value=f"${latest['Close']:.2f}",
                delta=f"{price_change:.2f} ({price_change_pct:.2f}%)",
                delta_color="normal"
            )
            
        with col2:
            st.metric(
                label="RSI (14)",
                value=f"{latest['RSI_14']:.2f}",
                delta=f"{latest['RSI_14'] - prev['RSI_14']:.2f}",
                help=">70 is Overbought, <30 is Oversold."
            )
            
        with col3:
             st.metric(
                label="SMA (50)",
                value=f"${latest['SMA_50']:.2f}",
                delta=f"${latest['Close'] - latest['SMA_50']:.2f} (Dist to Price)"
             )
             
        with col4:
            st.metric(
                label="Volume",
                value=f"{latest['Volume']:,.0f}"
            )
            
        st.markdown("---")
        
        # --- AI ML RECOMMENDATION PANEL ---
        st.subheader("🤖 AI Insights & Recommendations")
        
        if "ml_signal" in result and result["ml_signal"]:
            signal_data = result["ml_signal"]
            signal_type = signal_data.get("signal", "Hold")
            conf = signal_data.get("confidence", 0.0) * 100
            
            # Change color based on signal
            if signal_type == "Buy":
                box_color = "rgba(0, 255, 0, 0.1)"
                border_color = "green"
            elif signal_type == "Sell":
                box_color = "rgba(255, 0, 0, 0.1)"
                border_color = "red"
            else:
                box_color = "rgba(128, 128, 128, 0.1)"
                border_color = "gray"
                
            st.markdown(f"""
            <div style="background-color: {box_color}; border: 1px solid {border_color}; padding: 15px; border-radius: 5px; text-align: center; margin-bottom: 20px;">
                <h3 style="margin: 0; padding: 0;">Random Forest Signal: <strong>{signal_type}</strong></h3>
                <p style="margin: 0; padding: 5px 0 0 0;">Confidence Score: <strong>{conf:.1f}%</strong></p>
                <p style="font-size: 0.8em; margin: 0;"><em>Based on recent momentum and moving average positioning.</em></p>
            </div>
            """, unsafe_allow_html=True)
            
        else:
            st.info("AI Signal data is generating. Check back soon.")
            
        st.markdown("---")
        # ----------------------------------
        
        # Row 2: Price Chart
        st.subheader("Price Action & Moving Averages")
        price_fig = create_price_chart(df)
        st.plotly_chart(price_fig, use_container_width=True)
        
        st.markdown("---")
        
        # Row 3: RSI Chart
        st.subheader("Relative Strength Index (RSI)")
        rsi_fig = create_rsi_chart(df)
        st.plotly_chart(rsi_fig, use_container_width=True)
        
        st.markdown("---")
        
        # Row 4: Future Forecast Chart
        st.subheader("📈 LSTM AI Future Price Forecast")
        st.markdown("This projection uses a recurrent neural network to extrapolate price action for the next 30 days.")
        
        if "ml_forecasts" in result and result["ml_forecasts"] and "forecast_path" in result["ml_forecasts"]:
            forecast_data = result["ml_forecasts"]
            forecast_path = forecast_data["forecast_path"]
            
            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                st.metric("1-Day Forecast", f"${forecast_data.get('1_day', 0):.2f}")
            with f_col2:
                st.metric("7-Day Forecast", f"${forecast_data.get('7_days', 0):.2f}")
            with f_col3:
                st.metric("30-Day Forecast", f"${forecast_data.get('30_days', 0):.2f}")
                
            forecast_fig = create_forecast_chart(df, forecast_path)
            st.plotly_chart(forecast_fig, use_container_width=True)
        else:
            st.info("Forecast data requires more historical context or is still computing.")
        
        # Optional Data Table
        with st.expander("View Raw Data"):
            st.dataframe(df.sort_values(by="Date", ascending=False).head(50))
