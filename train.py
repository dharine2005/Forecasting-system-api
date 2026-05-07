import pandas as pd
import numpy as np
import pickle

from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

print("🚀 Starting training...")

# =========================
# LOAD DATA
# =========================
df = pd.read_excel("data/sales_data.xlsx")

print("Original Columns:", df.columns)

# =========================
# RENAME COLUMNS
# =========================
df.rename(columns={
    'State': 'state',
    'Date': 'date',
    'Total': 'sales'
}, inplace=True)

# KEEP REQUIRED COLUMNS
df = df[['state', 'date', 'sales']]

# =========================
# CLEAN DATE
# =========================
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df = df.dropna(subset=['date'])

# =========================
# CLEAN SALES
# =========================
df['sales'] = (
    df['sales']
    .astype(str)
    .str.replace(',', '', regex=False)
)

df['sales'] = pd.to_numeric(df['sales'], errors='coerce')

df = df.dropna(subset=['sales'])

# =========================
# SCALE DOWN HUGE VALUES
# =========================
df['sales'] = df['sales'] / 1000000

# REMOVE NEGATIVE VALUES
df = df[df['sales'] >= 0]

print("\n✅ Cleaned Sales Sample:")
print(df['sales'].head())

# =========================
# HOLIDAY FEATURE
# =========================
df['is_holiday'] = df['date'].dt.dayofweek >= 5

# SORT DATA
df = df.sort_values(['state', 'date'])

# STORE MODELS
models = {}

# =========================
# TRAIN FOR EACH STATE
# =========================
for state in df['state'].unique():

    print(f"\n📍 Training for state: {state}")

    data = df[df['state'] == state].copy()

    # KEEP REQUIRED
    data = data[['date', 'sales', 'is_holiday']]

    # DAILY RESAMPLING
    data = data.set_index('date')

    data = data.resample('D').sum()

    # FILL MISSING SALES
    data['sales'] = data['sales'].replace(0, np.nan)
    data['sales'] = data['sales'].ffill()

    data = data.reset_index()

    # =========================
    # FEATURE ENGINEERING
    # =========================
    data['lag_1'] = data['sales'].shift(1)
    data['lag_7'] = data['sales'].shift(7)
    data['lag_30'] = data['sales'].shift(30)

    data['rolling_mean_7'] = data['sales'].rolling(7).mean()
    data['rolling_std_7'] = data['sales'].rolling(7).std()

    data['day_of_week'] = data['date'].dt.dayofweek
    data['month'] = data['date'].dt.month

    data = data.dropna()

    print("\n📊 Sales Statistics:")
    print(data['sales'].describe())

    # =========================
    # TRAIN TEST SPLIT
    # =========================
    split = int(len(data) * 0.8)

    train = data[:split]
    test = data[split:]

    # =========================
    # ARIMA
    # =========================
    print("Training ARIMA...")

    model_arima = ARIMA(
        train['sales'],
        order=(5,1,0)
    ).fit()

    pred_arima = model_arima.forecast(
        steps=len(test)
    )

    # =========================
    # PROPHET
    # =========================
    print("Training Prophet...")

    prophet_df = train[['date', 'sales']].rename(
        columns={'date': 'ds', 'sales': 'y'}
    )

    model_prophet = Prophet()

    model_prophet.fit(prophet_df)

    future = model_prophet.make_future_dataframe(
        periods=len(test)
    )

    forecast = model_prophet.predict(future)

    pred_prophet = forecast['yhat'][-len(test):]

    # =========================
    # XGBOOST
    # =========================
    print("Training XGBoost...")

    features = [
        'lag_1',
        'lag_7',
        'lag_30',
        'rolling_mean_7',
        'rolling_std_7',
        'day_of_week',
        'month'
    ]

    X_train = train[features]
    y_train = train['sales']

    X_test = test[features]

    scaler = MinMaxScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model_xgb = XGBRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1
    )

    model_xgb.fit(
        X_train_scaled,
        y_train
    )

    pred_xgb = model_xgb.predict(
        X_test_scaled
    )

    # =========================
    # LSTM
    # =========================
    print("Training LSTM...")

    X_train_lstm = np.array(X_train_scaled).reshape(
        (X_train_scaled.shape[0],
         X_train_scaled.shape[1],
         1)
    )

    model_lstm = Sequential()

    model_lstm.add(
        LSTM(
            50,
            activation='relu',
            input_shape=(
                X_train_scaled.shape[1],
                1
            )
        )
    )

    model_lstm.add(Dense(1))

    model_lstm.compile(
        optimizer='adam',
        loss='mse'
    )

    model_lstm.fit(
        X_train_lstm,
        y_train,
        epochs=5,
        verbose=0
    )

    # =========================
    # EVALUATION
    # =========================
    mae_arima = mean_absolute_error(
        test['sales'],
        pred_arima
    )

    mae_prophet = mean_absolute_error(
        test['sales'],
        pred_prophet
    )

    mae_xgb = mean_absolute_error(
        test['sales'],
        pred_xgb
    )

    print("\n📈 MODEL SCORES")
    print("ARIMA:", mae_arima)
    print("Prophet:", mae_prophet)
    print("XGBoost:", mae_xgb)

    # =========================
    # FORCE PROPHET
    # =========================
    best = "prophet"

    print("🏆 Selected Model:", best)

    models[state] = (
        model_prophet,
        "prophet"
    )

# =========================
# SAVE MODELS
# =========================
with open("model.pkl", "wb") as f:
    pickle.dump(models, f)

print("\n✅ Training complete")
print("✅ model.pkl saved successfully")