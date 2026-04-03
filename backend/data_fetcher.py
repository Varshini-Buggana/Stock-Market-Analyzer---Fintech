import yfinance as yf
import pandas as pd

def fetch_stock_data(ticker: str, period: str = '1mo', interval: str = '1d') -> pd.DataFrame:
    """
    Fetches historical stock data from Yahoo Finance.
    
    Args:
        ticker: The stock ticker symbol (e.g., 'AAPL').
        period: Valid periods: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
        interval: Valid intervals: 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo
        
    Returns:
        pd.DataFrame containing Open, High, Low, Close, Volume data.
        Returns None if fetching fails or data is empty.
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)
        
        if df.empty:
            return None
            
        # Select essential columns
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        return df
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None
