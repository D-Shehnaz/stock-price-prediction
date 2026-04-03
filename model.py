import pandas as pd
import numpy as np
import yfinance as yf

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------------
# 1. Download Stock Data
# -----------------------------------
def get_stock_data(ticker, start, end):

    data = yf.download(ticker, start=start, end=end)

    if data.empty:
        raise ValueError("No stock data found. Please check ticker or date range.")

    data = data[['Open', 'High', 'Low', 'Close', 'Volume']]

    return data


# -----------------------------------
# 2. Feature Engineering
# -----------------------------------
def feature_engineering(data):

    data['MA10'] = data['Close'].rolling(window=10).mean()

    data['MA20'] = data['Close'].rolling(window=20).mean()

    data['Returns'] = data['Close'].pct_change()

    data['Volatility'] = data['Returns'].rolling(window=10).std()

    data = data.dropna()

    return data


# -----------------------------------
# 3. Train Machine Learning Models
# -----------------------------------
def train_models(data):

    if len(data) < 30:
        raise ValueError("Not enough data. Select larger date range.")

    X = data[['Open','High','Low','Volume','MA10','MA20','Volatility']]
    y = data['Close']

    split = int(len(data) * 0.8)

    X_train = X[:split]
    X_test = X[split:]

    y_train = y[:split]
    y_test = y[split:]

    # Models
    lr = LinearRegression()
    rf = RandomForestRegressor(n_estimators=100, random_state=42)

    # Train
    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    # Predictions
    lr_pred = lr.predict(X_test)
    rf_pred = rf.predict(X_test)

    # Evaluation Metrics
    metrics = {

        "LR_MAE": float(mean_absolute_error(y_test, lr_pred)),
        "LR_RMSE": float(np.sqrt(mean_squared_error(y_test, lr_pred))),
        "LR_R2": float(r2_score(y_test, lr_pred)),

        "RF_MAE": float(mean_absolute_error(y_test, rf_pred)),
        "RF_RMSE": float(np.sqrt(mean_squared_error(y_test, rf_pred))),
        "RF_R2": float(r2_score(y_test, rf_pred))

    }

    return rf, X_test, y_test, rf_pred, metrics


# -----------------------------------
# 4. Predict Future Stock Prices
# -----------------------------------
def predict_future(model, data, days):

    last_row = data.iloc[-1]

    future_predictions = []

    for i in range(days):

        features = [
            last_row['Open'],
            last_row['High'],
            last_row['Low'],
            last_row['Volume'],
            last_row['MA10'],
            last_row['MA20'],
            last_row['Volatility']
        ]

        # Convert to correct shape (2D)
        features = np.array(features).reshape(1, -1)

        prediction = model.predict(features)[0]

        future_predictions.append(float(prediction))

    return future_predictions