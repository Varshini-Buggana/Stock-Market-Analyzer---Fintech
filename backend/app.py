from flask import Flask, request, jsonify
from flask_cors import CORS
from data_fetcher import fetch_stock_data
from indicators import add_indicators
from lstm_model import generate_forecasts
from classifier_model import get_recommendation

app = Flask(__name__)
CORS(app)  # Enable CORS for Streamlit frontend

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({"status": "ok", "message": "Backend is running!"})

@app.route('/api/data', methods=['GET'])
def get_stock_data():
    ticker = request.args.get('ticker')
    period = request.args.get('period', '1mo')
    interval = request.args.get('interval', '1d')

    if not ticker:
        return jsonify({"error": "Ticker symbol is required"}), 400

    try:
        # Fetch raw data
        raw_data = fetch_stock_data(ticker, period, interval)
        
        if raw_data is None or raw_data.empty:
            return jsonify({"error": f"No data found for ticker {ticker}"}), 404

        # Add technical indicators
        processed_data = add_indicators(raw_data)

        # Convert index (Dates) to a column
        processed_data.reset_index(inplace=True)

        # Handle NaNs created by indicator windows
        processed_data.fillna(value=None, method='bfill', inplace=True)
        # Fill any remaining NaNs with 0 (for very short periods where bfill might fail entirely)
        processed_data.fillna(0, inplace=True)
        
        # --- ML ENHANCEMENTS ---
        # Get AI Forecasting (LSTM)
        forecasts = generate_forecasts(processed_data)
        
        # Get ML Buy/Sell Signal (Random Forest)
        recommendation = get_recommendation(processed_data)
        # -----------------------

        # Convert to dictionary format (records)
        data_records = processed_data.to_dict(orient='records')
        
        # Return as JSON
        return jsonify({
            "ticker": ticker.upper(),
            "period": period,
            "interval": interval,
            "data": data_records,
            "ml_forecasts": forecasts,
            "ml_signal": recommendation
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
