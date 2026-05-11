# 🚀 FinAI Intelligence System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**FinAI Intelligence System** is a professional-grade, AI-powered financial intelligence dashboard built with Streamlit. It integrates deep learning, statistical modeling, and reinforcement learning to provide comprehensive market analysis, price prediction, and risk management.

---

## ✨ Key Features

### 📊 1. Market Intelligence Dashboard
*   **Real-time Data**: Live stock price fetching via Yahoo Finance.
*   **Technical Analysis**: Automatic calculation of 20-day Moving Averages and RSI.
*   **Intelligent Signals**: Risk-adjusted BUY/SELL/HOLD recommendations based on mean reversion and momentum.

### 🔮 2. AI Forecasting Hub
*   **Statistical Modeling**: ARIMA models for robust trend forecasting.
*   **Deep Learning**: LSTM (Long Short-Term Memory) neural networks for non-linear price prediction.
*   **Confidence Metrics**: Real-time confidence scoring for predictions.

### 🧠 3. Sentiment Engine
*   **NLP Analysis**: BERT-based sentiment analysis of the latest news headlines.
*   **Visual Sentiment Index**: Interactive gauge showing market mood from Panic to Optimism.

### 🤖 4. RL Strategy Backtesting
*   **Agent Trading**: Reinforcement Learning (PPO) agents trained to trade in simulated environments.
*   **Comparison**: Direct performance benchmarking against "Buy & Hold" strategies.

### 🛡️ 5. Risk & Fraud Analytics
*   **Anomaly Detection**: Isolation Forest algorithms to detect suspicious transaction patterns.
*   **Credit Risk Scoring**: Machine learning models to evaluate financial reliability.

### ⚡ 6. Execution & HFT
*   **Market Impact**: Slippage calculation based on order size and market volatility.
*   **HFT Signals**: High-frequency micro-trend detection for instant trading cues.

---

## 🛠️ Tech Stack

*   **UI/Frontend**: [Streamlit](https://streamlit.io/)
*   **Data Processing**: Pandas, NumPy, Scipy
*   **Visualization**: Plotly (Interactive Charts)
*   **Financial Data**: YFinance
*   **Machine Learning**: Scikit-learn
*   **Deep Learning**: TensorFlow (LSTM)
*   **NLP**: Transformers (BERT)
*   **Statistics**: Statsmodels (ARIMA)
*   **Reinforcement Learning**: Stable Baselines 3 (PPO)

---

## 🚀 Getting Started

### Prerequisites
*   Python 3.8 or higher
*   pip (Python package manager)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/stock_intelligence_system.git
   cd stock_intelligence_system
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**:
   ```bash
   streamlit run app.py
   ```

---

## 📂 Project Structure

```text
stock_intelligence_system/
├── app.py                  # Main Streamlit application
├── data_manager.py         # Financial data retrieval (YFinance)
├── models_prediction.py    # ARIMA & LSTM forecasting models
├── sentiment_engine.py     # BERT NLP sentiment analysis
├── trading_agent.py        # RL Trading environment & agent
├── portfolio_manager.py    # Optimization & asset allocation
├── credit_scoring.py       # Credit risk modeling
├── fraud_detector.py       # Anomaly detection logic
├── market_impact.py        # Slippage & execution math
├── hft_signals.py          # Micro-trend signal generation
└── requirements.txt        # Project dependencies
```

---

## 👨‍💻 Developed By
**Ankur Singh**
*Capstone Project 2026*

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
