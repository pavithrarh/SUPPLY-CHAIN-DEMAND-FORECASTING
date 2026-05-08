import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import joblib

# -------------------------------
# 1. LOAD FINAL DATA
# -------------------------------
print("Loading final dataset...")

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
# 4. TRAIN MODEL
# -------------------------------
print("Training Linear Regression model...")

model = LinearRegression()

model.fit(X_train, y_train)

# -------------------------------
# 5. MAKE PREDICTIONS
# -------------------------------
print("Making predictions...")

predictions = model.predict(X_test)

# -------------------------------
# 6. EVALUATE MODEL
# -------------------------------
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\n📊 MODEL PERFORMANCE")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")

# -------------------------------
# 7. SAVE MODEL
# -------------------------------
joblib.dump(model, "baseline_model.pkl")

print("\n Model trained and saved successfully!")