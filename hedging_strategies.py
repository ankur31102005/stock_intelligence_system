import numpy as np

class HedgingStrategy:
    def __init__(self, portfolio_value, risk_tolerance=0.05):
        self.portfolio_value = portfolio_value
        self.risk_tolerance = risk_tolerance

    def delta_hedge(self, price, delta, option_count):
        """
        Simple delta hedging logic.
        Shares to hold = Delta * Number of Options
        """
        shares_to_hold = delta * option_count
        return shares_to_hold

    def calculate_var(self, returns, confidence_level=0.95):
        """
        Calculate Value at Risk (VaR).
        """
        return np.percentile(returns, 100 * (1 - confidence_level))

    def dynamic_rebalance(self, current_allocation, target_allocation, drift_threshold=0.05):
        """
        Rebalance if current allocation drifts too far from target.
        """
        rebalance_needed = False
        if abs(current_allocation - target_allocation) > drift_threshold:
            rebalance_needed = True
        return rebalance_needed
