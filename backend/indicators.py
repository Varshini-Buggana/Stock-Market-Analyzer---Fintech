import pandas as pd
import pandas_ta as ta

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates and adds technical indicators (RSI, SMAs, EMAs) to the dataframe.
    
    Args:
        df: pd.DataFrame containing at least 'Close' column.
        
    Returns:
        pd.DataFrame with added indicator columns.
    """
    # Create a copy to avoid modifying the original dataframe
    data = df.copy()

    # Calculate RSI (14 periods)
    # The default pandas-ta RSI period is 14
    data['RSI_14'] = ta.rsi(data['Close'], length=14)

    # Calculate SMAs (20, 50, 200 periods)
    data['SMA_20'] = ta.sma(data['Close'], length=20)
    data['SMA_50'] = ta.sma(data['Close'], length=50)
    data['SMA_200'] = ta.sma(data['Close'], length=200)

    # Calculate EMAs (9, 21 periods)
    data['EMA_9'] = ta.ema(data['Close'], length=9)
    data['EMA_21'] = ta.ema(data['Close'], length=21)

    return data
