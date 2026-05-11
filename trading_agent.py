try:
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO
    HAS_RL = True
except ImportError:
    HAS_RL = False

import numpy as np
import pandas as pd

class StockTradingEnv:
    """
    A custom stock trading environment for Reinforcement Learning.
    Actions: 0 = Hold, 1 = Buy, 2 = Sell
    """
    def __init__(self, df):
        if HAS_RL:
            # We only inherit if gym is available
            pass 
        self.df = df
        self.reward_range = (-np.inf, np.inf)
        self.action_space = spaces.Discrete(3)
        
        # State: Close price, Volume, and Balance
        self.observation_space = spaces.Box(
            low=0, high=np.inf, shape=(6,), dtype=np.float32)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = 10000
        self.shares_held = 0
        self.current_step = 0
        self.total_profit = 0
        return self._get_observation(), {}

    def _get_observation(self):
        # Features: Open, High, Low, Close, Volume, Balance
        obs = np.array([
            self.df.iloc[self.current_step]['Open'],
            self.df.iloc[self.current_step]['High'],
            self.df.iloc[self.current_step]['Low'],
            self.df.iloc[self.current_step]['Close'],
            self.df.iloc[self.current_step]['Volume'],
            self.balance
        ], dtype=np.float32)
        return obs

    def step(self, action):
        current_price = self.df.iloc[self.current_step]['Close']
        reward = 0
        
        if action == 1: # Buy
            if self.balance >= current_price:
                self.shares_held += 1
                self.balance -= current_price
        elif action == 2: # Sell
            if self.shares_held > 0:
                self.shares_held -= 1
                self.balance += current_price
                reward = current_price # Simple reward for selling
        
        self.current_step += 1
        done = self.current_step >= len(self.df) - 1
        
        # Total Portfolio Value
        portfolio_value = self.balance + (self.shares_held * current_price)
        self.total_profit = portfolio_value - 10000
        
        # Reward is change in portfolio value
        reward = self.total_profit
        
        return self._get_observation(), reward, done, False, {}

class TradingAgent:
    def __init__(self, df):
        if HAS_RL:
            self.env = StockTradingEnv(df)
            self.model = PPO("MlpPolicy", self.env, verbose=0)
        else:
            self.env = None
            self.model = None

    def train(self, total_timesteps=1000):
        if self.model:
            self.model.learn(total_timesteps=total_timesteps)

    def predict(self, obs):
        if self.model:
            action, _states = self.model.predict(obs)
            return action
        return 0 # Default Hold
