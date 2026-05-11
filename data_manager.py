import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class DataManager:
    def __init__(self):
        pass

    def get_stock_data(self, ticker, start_date, end_date, interval='1d'):
        """
        Fetch historical stock data from Yahoo Finance.
        """
        try:
            data = yf.download(ticker, start=start_date, end=end_date, interval=interval)
            if data.empty:
                return None
            
            # Aggressively handle MultiIndex columns
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = [col[0] for col in data.columns.values]
            
            # Ensure index is datetime
            data.index = pd.to_datetime(data.index)
                
            return data
        except Exception as e:
            print(f"Error fetching data for {ticker}: {e}")
            return None

    def get_intraday_data(self, ticker, period='1d', interval='1m'):
        """
        Fetch high-frequency intraday data.
        """
        try:
            data = yf.download(ticker, period=period, interval=interval)
            return data
        except Exception as e:
            print(f"Error fetching intraday data for {ticker}: {e}")
            return None

    def get_financial_news(self, ticker):
        """
        Mock function to simulate financial news fetching.
        In a real app, this would use NewsAPI or similar.
        """
        # Simulated news for demonstration
        news_items = [
            f"{ticker} reports record quarterly earnings, beating analyst expectations.",
            f"Analysts upgrade {ticker} to 'Strong Buy' citing market dominance.",
            f"Concerns over supply chain disruptions hit {ticker} stock price.",
            f"New regulatory hurdles could impact {ticker}'s long-term growth.",
            f"{ticker} announces strategic partnership with leading tech firm."
        ]
        return news_items

    def preprocess_for_lstm(self, data, window_size=60):
        """
        Preprocess stock data for LSTM model.
        """
        from sklearn.preprocessing import MinMaxScaler
        
        close_prices = data['Close'].values.reshape(-1, 1)
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(close_prices)
        
        X, y = [], []
        for i in range(window_size, len(scaled_data)):
            X.append(scaled_data[i-window_size:i, 0])
            y.append(scaled_data[i, 0])
            
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        return X, y, scaler

if __name__ == "__main__":
    dm = DataManager()
    data = dm.get_stock_data("AAPL", "2023-01-01", "2023-12-31")
    if data is not None:
        print(f"Successfully fetched {len(data)} rows of data.")
    else:
        print("Failed to fetch data.")
