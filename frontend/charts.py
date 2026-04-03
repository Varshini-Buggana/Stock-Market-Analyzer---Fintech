import plotly.graph_objects as go
import pandas as pd

def create_price_chart(df: pd.DataFrame) -> go.Figure:
    """
    Creates a candlestick chart overlayed with SMA and EMA indicators.
    """
    fig = go.Figure()

    # Base Candlestick
    fig.add_trace(go.Candlestick(
        x=df['Date'],
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price'
    ))

    # Optional: Add EMAs (Fast moving)
    if 'EMA_9' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['EMA_9'], mode='lines', 
                                 name='EMA 9', line=dict(color='orange', width=1.5)))
    if 'EMA_21' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['EMA_21'], mode='lines', 
                                 name='EMA 21', line=dict(color='yellow', width=1.5)))

    # Add SMAs (Slower moving)
    if 'SMA_20' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_20'], mode='lines', 
                                 name='SMA 20', line=dict(color='blue', width=1)))
    if 'SMA_50' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_50'], mode='lines', 
                                 name='SMA 50', line=dict(color='purple', width=2)))
    if 'SMA_200' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_200'], mode='lines', 
                                 name='SMA 200', line=dict(color='black', width=2)))

    # Layout modifications
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        template='plotly_white',
        margin=dict(l=40, r=40, b=40, t=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        yaxis_title="Price ($)",
        hovermode='x unified'
    )
    
    return fig


def create_rsi_chart(df: pd.DataFrame) -> go.Figure:
    """
    Creates a line chart for the RSI indicator with 30/70 highlight bands.
    """
    fig = go.Figure()

    if 'RSI_14' in df.columns:
        fig.add_trace(go.Scatter(
            x=df['Date'], 
            y=df['RSI_14'], 
            mode='lines', 
            name='RSI 14', 
            line=dict(color='purple', width=2)
        ))

    # Add Oversold/Overbought lines
    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought (70)", 
                  annotation_position="bottom right")
    fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold (30)", 
                  annotation_position="top right")

    fig.update_layout(
        template='plotly_white',
        margin=dict(l=40, r=40, b=40, t=10),
        yaxis=(dict(range=[0, 100], title="RSI Value")),
        xaxis_title="Date",
        hovermode='x unified'
    )

    return fig

def create_forecast_chart(df: pd.DataFrame, forecast_prices: list) -> go.Figure:
    """
    Creates a line chart showing historical prices and a 30-day LSTM projection.
    """
    fig = go.Figure()

    # Historical Prices
    fig.add_trace(go.Scatter(
        x=df['Date'], 
        y=df['Close'], 
        mode='lines', 
        name='Historical Price', 
        line=dict(color='blue', width=2)
    ))
    
    # Forecast prices
    # We need to create future dates for the forecast
    last_date = df['Date'].iloc[-1]
    
    # Generate next 30 business days (approximate trading days)
    future_dates = pd.date_range(start=last_date, periods=len(forecast_prices) + 1, freq='B')[1:]
    
    # We want the forecast line to connect to the last historical point
    f_dates = [last_date] + list(future_dates)
    f_prices = [df['Close'].iloc[-1]] + forecast_prices
    
    fig.add_trace(go.Scatter(
        x=f_dates,
        y=f_prices,
        mode='lines',
        name='LSTM Forecast (30 Days)',
        line=dict(color='orange', width=2, dash='dash')
    ))
    
    fig.update_layout(
        template='plotly_white',
        margin=dict(l=40, r=40, b=40, t=10),
        yaxis_title="Price ($)",
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    return fig
