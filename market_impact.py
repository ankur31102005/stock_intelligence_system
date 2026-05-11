from sklearn.linear_model import LinearRegression
import numpy as np
import pandas as pd

class MarketImpactModel:
    def __init__(self):
        self.model = LinearRegression()

    def generate_impact_data(self, n_samples=500):
        """
        Generates synthetic data for market impact.
        Features: Trade Size, Market Volatility, Bid-Ask Spread
        Target: Price Change (Slippage)
        """
        np.random.seed(42)
        trade_size = np.random.exponential(1000, n_samples)
        volatility = np.random.normal(0.02, 0.005, n_samples)
        spread = np.random.normal(0.01, 0.002, n_samples)
        
        # Price change is proportional to trade size and volatility
        price_change = 0.0001 * trade_size * volatility + spread * 0.5 + np.random.normal(0, 0.001, n_samples)
        
        df = pd.DataFrame({
            'TradeSize': trade_size,
            'Volatility': volatility,
            'Spread': spread,
            'PriceChange': price_change
        })
        return df

    def train(self, df):
        X = df[['TradeSize', 'Volatility', 'Spread']]
        y = df['PriceChange']
        self.model.fit(X, y)
        return self.model.score(X, y)

    def predict_impact(self, trade_size, volatility, spread):
        features = np.array([[trade_size, volatility, spread]])
        return self.model.predict(features)[0]

class HedgingStrategy:
    def __init__(self, portfolio_value, risk_tolerance=0.05):
        self.portfolio_value = portfolio_value
        self.risk_tolerance = risk_tolerance

    def delta_hedge(self, price, delta, option_count):
        """
        Simple delta hedging logic.
        """
        shares_to_hold = delta * option_count
        return shares_to_hold

    def calculate_var(self, returns, confidence_level=0.95):
        """
        Calculate Value at Risk (VaR).
        """
        return np.percentile(returns, 100 * (1 - confidence_level))
