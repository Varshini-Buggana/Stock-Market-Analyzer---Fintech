import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import warnings

# Suppress verbose TF logging
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
warnings.filterwarnings('ignore')

def prepare_data(df, sequence_length=60):
    """
    Prepares data for LSTM forecasting.
    Uses Close price and optionally moving averages.
    """
    data = df.copy()
    
    # Fill any NaNs
    data.bfill(inplace=True)
    data.fillna(0, inplace=True)
    
    # We will forecast based on 'Close' price primarily
    features = ['Close']
    if 'SMA_20' in data.columns:
        features.append('SMA_20')
        
    dataset = data[features].values
    
    if len(dataset) < sequence_length + 10:
        return None, None, None, None, None
        
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dataset)
    
    # Create sequences
    X, y = [], []
    for i in range(sequence_length, len(scaled_data)):
        X.append(scaled_data[i-sequence_length:i])
        y.append(scaled_data[i, 0])  # Target is always 'Close' (index 0)
        
    X = np.array(X)
    y = np.array(y)
    
    # Use 80% for training
    train_len = int(len(X) * 0.8)
    X_train, y_train = X[:train_len], y[:train_len]
    X_test, y_test = X[train_len:], y[train_len:]
    
    return X_train, y_train, X_test, y_test, scaler

def build_fast_lstm(input_shape):
    """
    Builds a lightweight LSTM model for fast training.
    """
    model = Sequential()
    # Lightweight architecture: 1 LSTM layer
    model.add(LSTM(32, return_sequences=False, input_shape=input_shape))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1))
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def generate_forecasts(df):
    """
    Trains a fast LSTM model on the provided dataframe and returns forecasts
    for 1, 7, and 30 days into the future.
    """
    seq_length = 60
    X_train, y_train, X_test, y_test, scaler = prepare_data(df, sequence_length=seq_length)
    
    if X_train is None or len(X_train) == 0:
        return None # Not enough data
        
    # Build and train model
    model = build_fast_lstm((X_train.shape[1], X_train.shape[2]))
    
    # Fast training: low batch size, very few epochs
    model.fit(X_train, y_train, batch_size=16, epochs=5, verbose=0)
    
    # Now that the model is trained, let's predict into the future
    # Start with the last known sequence
    
    data = df.copy()
    features = ['Close']
    if 'SMA_20' in data.columns:
        features.append('SMA_20')
        
    last_known_data = data[features].values[-seq_length:]
    current_batch = scaler.transform(last_known_data)
    current_batch = current_batch.reshape((1, seq_length, len(features)))
    
    forecasts = []
    
    # Autoregressive generation for 30 days
    for _ in range(30):
        # Predict next day
        pred = model.predict(current_batch, verbose=0)[0][0]
        
        # Unscale to get real price
        # Create a dummy array matching the scaler's input dimension
        dummy = np.zeros((1, len(features)))
        dummy[0][0] = pred
        real_pred = scaler.inverse_transform(dummy)[0][0]
        
        forecasts.append(float(real_pred))
        
        # Update current batch: drop oldest, append new prediction
        # (For moving averages, we simplify by just copying the last known or 0, 
        # as strict autoregression on indicators is complex for this fast demo)
        next_step = np.zeros((1, len(features)))
        next_step[0][0] = pred
        if len(features) > 1:
            next_step[0][1] = current_batch[0, -1, 1] # Carry forward last SMA
            
        current_batch = np.append(current_batch[:, 1:, :], [next_step], axis=1)

    return {
        "1_day": forecasts[0],
        "7_days": forecasts[6],
        "30_days": forecasts[29],
        "forecast_path": forecasts
    }
