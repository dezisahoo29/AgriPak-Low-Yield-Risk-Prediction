import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "crop_data.csv"

# Load dataset
df = pd.read_csv(DATA_FILE)

target = "low_yield_risk"

# Separate features and target
X = df.drop(columns=[target])
y = df[target]

# Convert categorical columns into dummy variables
X_encoded = pd.get_dummies(X, drop_first=False, dtype=int)

# Calculate correlation with target
correlations = X_encoded.corrwith(y)

# Sort by absolute correlation
correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

print("\nFEATURE CORRELATION WITH TARGET")
print("--------------------------------")

print(correlations)

# Check high correlation
threshold = 0.90

high_corr = correlations[correlations.abs() > threshold]

print("\nLEAKAGE CHECK")
print("-------------")

if len(high_corr) > 0:
    print("Features with correlation above 0.90:")
    print(high_corr)
else:
    print("No feature has absolute correlation above 0.90.")

print("\nCorrelation analysis completed.")