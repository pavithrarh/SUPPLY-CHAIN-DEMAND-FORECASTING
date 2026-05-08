import pandas as pd

# -------------------------------
# 1. LOAD DATA
# -------------------------------
print("Loading data...")

sales = pd.read_csv("data/sales_train_validation.csv")
calendar = pd.read_csv("data/calendar.csv")

print("Data loaded successfully!")

# -------------------------------
# 2. TAKE SMALL SAMPLE (IMPORTANT)
# -------------------------------
# Use only first 5 products to avoid memory issues
sales = sales.head(5)

# -------------------------------
# 3. CONVERT WIDE → LONG FORMAT
# -------------------------------
print("Converting to long format...")

sales_long = sales.melt(
    id_vars=['id', 'item_id', 'dept_id', 'store_id', 'state_id'],
    var_name='d',
    value_name='sales'
)

# -------------------------------
# 4. MERGE WITH CALENDAR
# -------------------------------
print("Merging with calendar...")

data = sales_long.merge(calendar, on='d', how='left')

# -------------------------------
# 5. SELECT IMPORTANT COLUMNS
# -------------------------------
data = data[['date', 'item_id', 'sales', 'event_name_1']]

# -------------------------------
# 6. CONVERT DATE FORMAT
# -------------------------------
data['date'] = pd.to_datetime(data['date'])

# -------------------------------
# 7. SORT DATA
# -------------------------------
data = data.sort_values(by='date')

# -------------------------------
# 8. HANDLE MISSING VALUES
# -------------------------------
data['event_name_1'] = data['event_name_1'].fillna("No_Event")

# -------------------------------
# 9. SAVE CLEAN DATA
# -------------------------------
data.to_csv("data/processed_data.csv", index=False)

# -------------------------------
# 10. SHOW OUTPUT
# -------------------------------
print("\nProcessed Data Sample:")
print(data.head())

print("\n Preprocessing Completed Successfully!")