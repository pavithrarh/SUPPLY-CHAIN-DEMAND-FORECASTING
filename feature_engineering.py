import pandas as pd

# -------------------------------
# 1. LOAD PROCESSED DATA
# -------------------------------
print("Loading processed data...")

data = pd.read_csv("data/processed_data.csv")

# -------------------------------
# 2. CONVERT DATE COLUMN
# -------------------------------
data['date'] = pd.to_datetime(data['date'])

# -------------------------------
# 3. ENSURE SALES IS NUMERIC
# -------------------------------
# Convert sales column safely to numeric
data['sales'] = pd.to_numeric(data['sales'], errors='coerce')

# -------------------------------
# 4. SORT DATA
# -------------------------------
data = data.sort_values(by=['item_id', 'date'])

# -------------------------------
# 5. CREATE DATE FEATURES
# -------------------------------
print("Creating date features...")

data['day'] = data['date'].dt.day
data['month'] = data['date'].dt.month
data['weekday'] = data['date'].dt.weekday

# -------------------------------
# 6. CREATE LAG FEATURES
# -------------------------------
print("Creating lag features...")

data['lag_1'] = data.groupby('item_id')['sales'].shift(1)
data['lag_7'] = data.groupby('item_id')['sales'].shift(7)

# -------------------------------
# 7. CREATE ROLLING MEAN
# -------------------------------
print("Creating rolling mean...")

data['rolling_mean_3'] = (
    data.groupby('item_id')['sales']
    .transform(lambda x: x.rolling(window=3).mean())
)

# -------------------------------
# 8. ENCODE EVENT FEATURE
# -------------------------------
print("Encoding event feature...")

data['event'] = data['event_name_1'].apply(
    lambda x: 0 if x == "No_Event" else 1
)

# -------------------------------
# 9. DROP UNUSED COLUMN
# -------------------------------
data = data.drop(columns=['event_name_1'])

# -------------------------------
# 10. HANDLE MISSING VALUES
# -------------------------------
data = data.fillna(0)

# -------------------------------
# 11. SAVE FINAL DATA
# -------------------------------
data.to_csv("data/final_data.csv", index=False)

# -------------------------------
# 12. SHOW OUTPUT
# -------------------------------
print("\nFinal Data Sample:")
print(data.head())

print("\nFeature Engineering Completed Successfully!")