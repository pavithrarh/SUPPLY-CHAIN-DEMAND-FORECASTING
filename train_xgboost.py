import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor

# -------------------------------
# 1. LOAD DATA
# -------------------------------
print("Loading dataset...")

data = pd.read_csv("data/final_data.csv")

# -------------------------------
# 2. SELECT FEATURES
# -------------------------------
features = [
    'day',
    'month',
    'weekday',
    'lag_1',
    'lag_7',
    'rolling_mean_3',
    'event'
]

target = 'sales'

X = data[features]
y = data[target]

# -------------------------------
# 3. TRAIN TEST SPLIT
# -------------------------------
print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# 4. CREATE XGBOOST MODEL
# -------------------------------
print("Training XGBoost model...")

model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

# -------------------------------
# 5. TRAIN MODEL
# -------------------------------
model.fit(X_train, y_train)

# -------------------------------
# 6. MAKE PREDICTIONS
# -------------------------------
print("Making predictions...")

predictions = model.predict(X_test)

# -------------------------------
# 7. EVALUATE MODEL
# -------------------------------
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\n📊 XGBOOST PERFORMANCE")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")

# -------------------------------
# 8. SAVE MODEL
# -------------------------------
joblib.dump(model, "xgboost_model.pkl")

print("\nXGBoost model trained successfully!")