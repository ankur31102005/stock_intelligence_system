import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

class HFTSignalGenerator:
    def __init__(self):
        self.model = GradientBoostingClassifier()

    def create_features(self, df):
        """
        Create technical indicators for high-frequency data.
        """
        df['Returns'] = df['Close'].pct_change()
        df['MA5'] = df['Close'].rolling(window=5).mean()
        df['MA20'] = df['Close'].rolling(window=20).mean()
        df['Volatility'] = df['Returns'].rolling(window=10).std()
        df.dropna(inplace=True)
        return df

    def generate_signals(self, df):
        """
        Simple rule-based signal for demonstration.
        In a real HFT system, this would be a ML model.
        """
        df = self.create_features(df)
        signals = []
        for i in range(len(df)):
            if df.iloc[i]['Close'] > df.iloc[i]['MA5'] and df.iloc[i]['MA5'] > df.iloc[i]['MA20']:
                signals.append(1) # Buy
            elif df.iloc[i]['Close'] < df.iloc[i]['MA5'] and df.iloc[i]['MA5'] < df.iloc[i]['MA20']:
                signals.append(-1) # Sell
            else:
                signals.append(0) # Hold
        
        df['Signal'] = signals
        return df

if __name__ == "__main__":
    # Dummy intraday data
    data = {
        'Close': np.random.normal(150, 1, 100)
    }
    df = pd.DataFrame(data)
    hft = HFTSignalGenerator()
    result = hft.generate_signals(df)
    print(result.head())
