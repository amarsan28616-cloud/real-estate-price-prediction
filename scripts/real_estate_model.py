# scripts/real_estate_model.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- CONFIG ---

BASE_DIR = os.path.dirname(os.path.dirname(__file__))   # go to root folder
DATA_PATH = os.path.join(BASE_DIR, "data", "Real_Estate.csv")
# DATA_PATH =  "data/Real_Estate.csv"
OUTPUT_DIR = 'visuals'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- LOAD DATA ---
df = pd.read_csv(DATA_PATH)
print("Loaded:", df.shape)
print(df.head())

# --- QUICK CHECKS ---
print("\nMissing values per column:\n", df.isnull().sum())
print("\nData types:\n", df.dtypes)
print("\nDescriptive stats:\n", df.describe())

# --- NORMALIZE COLUMNS (map common header names) ---
# If your file uses different column names, adjust the keys here:
col_map = {
    'age': ['X2 house age', 'House age', 'X2_house_age'],
    'mrt': ['X3 distance to the nearest MRT station', 'Distance to the nearest MRT station'],
    'stores': ['X4 number of convenience stores', 'Number of convenience stores'],
    'lat': ['X5 latitude', 'Latitude'],
    'lon': ['X6 longitude', 'Longitude'],
    'price': ['Y house price of unit area', 'House price of unit area']
}

def find_col(possible_names):
    for n in possible_names:
        if n in df.columns:
            return n
    return None

age_col = find_col(col_map['age'])
mrt_col = find_col(col_map['mrt'])
stores_col = find_col(col_map['stores'])
lat_col = find_col(col_map['lat'])
lon_col = find_col(col_map['lon'])
price_col = find_col(col_map['price'])

print("Using columns:", age_col, mrt_col, stores_col, lat_col, lon_col, price_col)

# --- Keep only rows with valid price ---
df = df[[c for c in [age_col, mrt_col, stores_col, lat_col, lon_col, price_col] if c is not None]]
df = df.dropna(subset=[price_col])

# Convert to numeric
for c in df.columns:
    df[c] = pd.to_numeric(df[c], errors='coerce')

# --- VISUALS: histograms ---
for c in df.select_dtypes(include=[np.number]).columns:
    plt.figure(figsize=(6,4))
    plt.hist(df[c].dropna(), bins=30)
    plt.title(f'Histogram: {c}')
    plt.xlabel(c)
    plt.ylabel('Frequency')
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, f'hist_{c.replace(" ", "_")}.png')
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)

# --- SCATTER: age vs price
if age_col and price_col in df.columns:
    plt.figure(figsize=(6,4))
    plt.scatter(df[age_col], df[price_col], alpha=0.6)
    plt.xlabel('House age')
    plt.ylabel('Price per unit area')
    plt.title('House age vs Price')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'scatter_age_price.png'), dpi=150)
    plt.close()

# --- CORRELATION HEATMAP (matplotlib)
corr = df.corr(numeric_only=True)
plt.figure(figsize=(8,6))
plt.imshow(corr, cmap='coolwarm', interpolation='nearest')
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title('Correlation matrix')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_heatmap.png'), dpi=150)
plt.close()

# --- MODELING ---
features = [c for c in df.columns if c != price_col]
X = df[features].fillna(0)
y = df[price_col].fillna(0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# --- METRICS ---
mae = mean_absolute_error(y_test, y_pred)
# rmse = mean_squared_error(y_test, y_pred, squared=False)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")

# --- SAVE actual vs predicted plot ---
plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred, alpha=0.6)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, 'r--')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Actual vs Predicted')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'actual_vs_pred.png'), dpi=150)
plt.close()

print("All visuals saved to", OUTPUT_DIR)
