import os
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "steel_energy_processed.csv"
)

ORIGINAL_MODEL_PATH = os.path.join(
    BASE_DIR, "results", "best_energy_baseline_compressed.joblib"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "results", "small_deployment_model.joblib"
)


# Load dataset
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Usage_kWh"])
y = df["Usage_kWh"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)


# Load original preprocessing pipeline
original_pipeline = joblib.load(ORIGINAL_MODEL_PATH)

preprocessor = clone(original_pipeline.named_steps["preprocessor"])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)


# Try smaller Random Forest configurations
configurations = [
    {"n_estimators": 30, "max_depth": 18, "min_samples_leaf": 2},
    {"n_estimators": 40, "max_depth": 20, "min_samples_leaf": 2},
    {"n_estimators": 50, "max_depth": 20, "min_samples_leaf": 2}
]

best_rmse = float("inf")
best_pipeline = None

for config in configurations:

    print("\nTesting configuration:", config)

    model = RandomForestRegressor(
        **config,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_processed, y_train)

    predictions = model.predict(X_test_processed)

    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    total_nodes = sum(
        tree.tree_.node_count for tree in model.estimators_
    )

    print("RMSE:", round(rmse, 6))
    print("R2 Score:", round(r2, 6))
    print("Total Nodes:", total_nodes)

    if rmse < best_rmse:
        best_rmse = rmse

        best_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])


# Save the best smaller model
joblib.dump(best_pipeline, OUTPUT_PATH, compress=3)

print("\nBest deployment model saved successfully!")
print("Location:", OUTPUT_PATH)
print("Best RMSE:", best_rmse)