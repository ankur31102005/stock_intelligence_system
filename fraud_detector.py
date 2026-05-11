from sklearn.ensemble import IsolationForest
import numpy as np
import pandas as pd

class FraudDetector:
    def __init__(self, contamination=0.05):
        self.model = IsolationForest(contamination=contamination, random_state=42)

    def generate_dummy_transactions(self, n_samples=1000):
        """
        Generates synthetic transaction data.
        Features: Amount, Time, Location_Id, Device_Id
        """
        np.random.seed(42)
        amount = np.random.normal(100, 50, n_samples)
        time = np.random.randint(0, 24, n_samples)
        location = np.random.randint(0, 100, n_samples)
        
        # Add some outliers (fraudulent transactions)
        amount[0:10] = amount[0:10] * 10
        time[0:10] = 3 # Late night
        
        df = pd.DataFrame({
            'Amount': amount,
            'Time': time,
            'Location': location
        })
        return df

    def detect_anomalies(self, df):
        """
        Trains the Isolation Forest model and identifies anomalies.
        Returns -1 for outliers and 1 for inliers.
        """
        self.model.fit(df)
        predictions = self.model.predict(df)
        return predictions

if __name__ == "__main__":
    fd = FraudDetector()
    df = fd.generate_dummy_transactions()
    anomalies = fd.detect_anomalies(df)
    print(f"Detected {np.sum(anomalies == -1)} anomalies.")
