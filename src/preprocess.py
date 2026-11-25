import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

INPUT_FILE = DATA_DIR / "crop_data.csv"
TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"

# Load dataset
df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)

# Clean column names
df.columns = df.columns.str.strip()

# Remove extra spaces from categorical values
categorical_columns = [
    "region",
    "soil_type",
    "crop",
    "weather_condition"
]

for column in categorical_columns:
    df[column] = df[column].astype(str).str.strip()

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate records:", df.duplicated().sum())

# Validate target column
target = "low_yield_risk"

if target not in df.columns:
    raise ValueError("Target column not found!")

if df[target].isnull().any():
    raise ValueError("Target column contains missing values!")

if not set(df[target].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

# Separate features and target
X = df.drop(columns=[target])
y = df[target]

# Stratified 80:20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Combine features and target
train_data = X_train.copy()
train_data[target] = y_train

test_data = X_test.copy()
test_data[target] = y_test

# Save split datasets
train_data.to_csv(TRAIN_FILE, index=False)
test_data.to_csv(TEST_FILE, index=False)

# Display results
print("\nPreprocessing completed successfully!")

print("\nTraining dataset shape:", train_data.shape)
print("Testing dataset shape:", test_data.shape)

print("\nTraining target distribution:")
print(train_data[target].value_counts(normalize=True) * 100)

print("\nTesting target distribution:")
print(test_data[target].value_counts(normalize=True) * 100)

print("\nFiles saved:")
print(TRAIN_FILE)
print(TEST_FILE)
