import pandas as pd
import numpy as np

# 1. Load original dataset
df = pd.read_csv(
    "data/steel_dataset/Steel_industry_data.csv"
)

print("Original Dataset Shape:", df.shape)

# 2. Convert date column to datetime
df["date"] = pd.to_datetime(
    df["date"],
    format="%d/%m/%Y %H:%M",
    errors="raise"
)

# 3. Extract date-related features
df["hour"] = df["date"].dt.hour

df["day_of_week"] = df["date"].dt.day_name()

df["month"] = df["date"].dt.month

df["is_weekend"] = (
    df["date"].dt.dayofweek >= 5
).astype(int)

# 4. Create Power Factor Ratio
df["Power_Factor_Ratio"] = (
    df["Leading_Current_Power_Factor"]
    / df["Lagging_Current_Power_Factor"].replace(0, np.nan)
)

# 5. Drop original date column
df.drop(columns=["date"], inplace=True)

# 6. Check potential target leakage
print("\nCorrelation with Target:")
print(
    df.select_dtypes(include="number")
    .corr()["Usage_kWh"]
    .sort_values(ascending=False)
)

# CO2 is excluded because it may be derived
# from energy consumption and cause target leakage.
df.drop(columns=["CO2(tCO2)"], inplace=True)

# 7. Handle any infinite values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Remove redundant original date-related columns
df.drop(columns=["WeekStatus", "Day_of_week"], inplace=True)

# Handle missing values created by ratio calculation
df["Power_Factor_Ratio"] = df["Power_Factor_Ratio"].fillna(
    df["Power_Factor_Ratio"].median()
)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Save processed dataset
df.to_csv(
    "data/steel_energy_processed.csv",
    index=False
)

print("\nProcessed Dataset Shape:", df.shape)
print("\nProcessed Dataset Columns:")
print(df.columns.tolist())

print("\nPreprocessing completed successfully!")