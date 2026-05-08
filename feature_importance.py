import pandas as pd
import matplotlib.pyplot as plt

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
# 3. TRAIN MODEL
# -------------------------------
print("Training XGBoost model...")

model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

model.fit(X, y)

# -------------------------------
# 4. GET FEATURE IMPORTANCE
# -------------------------------
importance = model.feature_importances_

importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': importance
})

# Sort values
importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

# -------------------------------
# 5. PRINT IMPORTANCE
# -------------------------------
print("\n📊 Feature Importance:")
print(importance_df)

# -------------------------------
# 6. PLOT GRAPH
# -------------------------------
plt.figure(figsize=(10, 6))

plt.bar(
    importance_df['Feature'],
    importance_df['Importance']
)

plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.title("Feature Importance - Demand Forecasting")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

print("\n✅ Feature importance visualization completed!")