import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def prepare_classification_data(df, prediction_horizon=7, threshold=0.02):
    """
    Creates labels based on future price movements to train a classifier.
    If price in `prediction_horizon` days is > threshold higher -> Buy (2)
    If price in `prediction_horizon` days is < threshold lower -> Sell (0)
    Else -> Hold (1)
    """
    data = df.copy()
    
    # Create target: % change in 'prediction_horizon' days into the future
    data['Future_Return'] = data['Close'].shift(-prediction_horizon) / data['Close'] - 1
    
    # Default to Hold (1)
    data['SignalTarget'] = 1 
    
    # Buy (2)
    data.loc[data['Future_Return'] > threshold, 'SignalTarget'] = 2
    # Sell (0)
    data.loc[data['Future_Return'] < -threshold, 'SignalTarget'] = 0
    
    # Drop rows where we don't have future data
    data.dropna(subset=['Future_Return'], inplace=True)
    
    # Feature Engineering (use existing indicators)
    features = []
    if 'RSI_14' in data.columns:
        features.append('RSI_14')
    if 'SMA_20' in data.columns and 'SMA_50' in data.columns:
        # Distance between SMAs as momentum
        data['SMA_Dist'] = (data['SMA_20'] - data['SMA_50']) / data['SMA_50']
        features.append('SMA_Dist')
    if 'EMA_9' in data.columns and 'EMA_21' in data.columns:
        data['EMA_Dist'] = (data['EMA_9'] - data['EMA_21']) / data['EMA_21']
        features.append('EMA_Dist')
        
    data.dropna(subset=features, inplace=True)
    
    return data[features], data['SignalTarget']

def get_recommendation(df):
    """
    Trains a fast Random Forest classifier and predicts the current signal.
    """
    X, y = prepare_classification_data(df)
    
    if len(X) < 100:
         return {"signal": "Hold", "confidence": 0.0, "reason": "Insufficient Data"}
         
    # Train the Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(X, y)
    
    # Prepare the most recent data point for prediction
    # We must ensure we calculate the same features for the latest row
    latest_data = df.copy()
    
    if 'SMA_20' in latest_data.columns and 'SMA_50' in latest_data.columns:
        latest_data['SMA_Dist'] = (latest_data['SMA_20'] - latest_data['SMA_50']) / latest_data['SMA_50']
    if 'EMA_9' in latest_data.columns and 'EMA_21' in latest_data.columns:
        latest_data['EMA_Dist'] = (latest_data['EMA_9'] - latest_data['EMA_21']) / latest_data['EMA_21']
        
    features = [f for f in X.columns]
    
    latest_row = latest_data[features].iloc[-1:]
    
    # Predict
    pred = rf.predict(latest_row)[0]
    probs = rf.predict_proba(latest_row)[0]
    
    confidence = max(probs)
    
    signal_map = {0: "Sell", 1: "Hold", 2: "Buy"}
    
    return {
        "signal": signal_map[pred],
        "confidence": float(confidence),
        "details": {
            "buy_prob": float(probs[list(rf.classes_).index(2)] if 2 in rf.classes_ else 0),
            "hold_prob": float(probs[list(rf.classes_).index(1)] if 1 in rf.classes_ else 0),
            "sell_prob": float(probs[list(rf.classes_).index(0)] if 0 in rf.classes_ else 0),
        }
    }
