import numpy as np
import pandas as pd
from scipy.optimize import minimize

class PortfolioManager:
    def __init__(self, tickers, data):
        self.tickers = tickers
        self.data = data # Dataframe with Close prices for all tickers

    def calculate_returns(self):
        returns = self.data.pct_change().dropna()
        return returns

    def portfolio_performance(self, weights, returns):
        portfolio_return = np.sum(returns.mean() * weights) * 252
        portfolio_std = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
        return portfolio_return, portfolio_std

    def negative_sharpe_ratio(self, weights, returns, risk_free_rate=0.01):
        p_ret, p_std = self.portfolio_performance(weights, returns)
        return -(p_ret - risk_free_rate) / p_std

    def optimize_portfolio(self):
        returns = self.calculate_returns()
        num_assets = len(self.tickers)
        args = (returns)
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for asset in range(num_assets))
        initial_weights = num_assets * [1. / num_assets,]
        
        optimized = minimize(self.negative_sharpe_ratio, initial_weights, args=args,
                             method='SLSQP', bounds=bounds, constraints=constraints)
        
        return optimized.x

if __name__ == "__main__":
    # Dummy data
    tickers = ['AAPL', 'GOOGL', 'MSFT']
    data = pd.DataFrame(np.random.normal(0.001, 0.02, (100, 3)), columns=tickers).cumsum() + 100
    pm = PortfolioManager(tickers, data)
    weights = pm.optimize_portfolio()
    print(f"Optimized Weights: {weights}")
