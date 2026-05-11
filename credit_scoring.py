from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np

class CreditScoringModel:
    def __init__(self):
        self.rf_model = RandomForestClassifier(n_estimators=100)
        self.gb_model = GradientBoostingClassifier()
        self.lr_model = LogisticRegression()

    def generate_dummy_data(self, n_samples=1000):
        """
        Generates synthetic financial data for credit scoring.
        Features: Income, Debt, Age, Savings, Payment_History
        Target: Credit_Score_Category (0=Low, 1=Medium, 2=High)
        """
        np.random.seed(42)
        income = np.random.normal(50000, 15000, n_samples)
        debt = np.random.normal(20000, 10000, n_samples)
        age = np.random.randint(18, 70, n_samples)
        savings = np.random.normal(10000, 5000, n_samples)
        history = np.random.randint(0, 2, n_samples) # 1 = Good history
        
        # Simple rule-based target generation
        score = (income * 0.4 - debt * 0.3 + savings * 0.2 + history * 5000)
        target = pd.cut(score, bins=3, labels=[0, 1, 2]).astype(int)
        
        df = pd.DataFrame({
            'Income': income,
            'Debt': debt,
            'Age': age,
            'Savings': savings,
            'History': history,
            'Target': target
        })
        return df

    def train_models(self, df):
        X = df.drop('Target', axis=1)
        y = df['Target']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        
        self.rf_model.fit(X_train, y_train)
        self.gb_model.fit(X_train, y_train)
        self.lr_model.fit(X_train, y_train)
        
        results = {
            'Random Forest': accuracy_score(y_test, self.rf_model.predict(X_test)),
            'Gradient Boosting': accuracy_score(y_test, self.gb_model.predict(X_test)),
            'Logistic Regression': accuracy_score(y_test, self.lr_model.predict(X_test))
        }
        return results

    def predict(self, features):
        return self.rf_model.predict(features)
