"""
Run this ONCE on your local machine:
    python train.py

Make sure superstore.csv is in the same folder.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

print("📂 Loading dataset...")
df = pd.read_csv("superstore.csv", encoding="latin-1")

drop_cols = [
    "Row ID", "Order ID", "Customer ID", "Customer Name",
    "Product ID", "Product Name", "Country", "City", "Postal Code"
]
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

df["Order Date"]    = pd.to_datetime(df["Order Date"], dayfirst=False, errors="coerce")
df["Ship Date"]     = pd.to_datetime(df["Ship Date"],  dayfirst=False, errors="coerce")
df["Shipping Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
df.drop(columns=["Order Date", "Ship Date"], inplace=True)
df.dropna(inplace=True)

print(f"✅ Dataset shape: {df.shape}")

cat_cols = df.select_dtypes(include="object").columns.tolist()
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
print(f"✅ Encoded: {cat_cols}")

X = df.drop(columns=["Sales"])
y = df["Sales"]
feature_cols = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print("🚀 Training XGBoost...")
model = XGBRegressor(
    n_estimators=200, learning_rate=0.05, max_depth=6,
    subsample=0.8, colsample_bytree=0.8,
    random_state=42, verbosity=0, tree_method="hist"
)
model.fit(X_train_sc, y_train)

preds = model.predict(X_test_sc)
mae   = mean_absolute_error(y_test, preds)
r2    = r2_score(y_test, preds)
print(f"✅ MAE: ${mae:,.2f}  |  R²: {r2:.4f}")

for fname, obj in {
    "model.pkl":        model,
    "scaler.pkl":       scaler,
    "encoders.pkl":     encoders,
    "feature_cols.pkl": feature_cols,
    "metrics.pkl":      {"mae": mae, "r2": r2},
}.items():
    with open(fname, "wb") as f:
        pickle.dump(obj, f)
    print(f"💾 Saved {fname}")

print("\n🎉 Done! Upload the 5 .pkl files + app.py + Dockerfile + README.md to HF Spaces.")
