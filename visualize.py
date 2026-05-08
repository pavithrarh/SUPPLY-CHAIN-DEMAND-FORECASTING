import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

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
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# 4. TRAIN MODEL
# -------------------------------
model = LinearRegression()

model.fit(X_train, y_train)

# -------------------------------
# 5. PREDICT
# -------------------------------
predictions = model.predict(X_test)

# -------------------------------
# 6. RESET INDEX
# -------------------------------
y_test = y_test.reset_index(drop=True)

# -------------------------------
# 7. PLOT GRAPH
# -------------------------------
plt.figure(figsize=(12, 6))

plt.plot(y_test[:100], label='Actual Sales')
plt.plot(predictions[:100], label='Predicted Sales')

plt.xlabel("Samples")
plt.ylabel("Sales")
plt.title("Actual vs Predicted Sales")

plt.legend()

plt.show()

print("\nVisualization completed!")