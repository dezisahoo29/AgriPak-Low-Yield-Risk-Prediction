import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load processed dataset
df = pd.read_csv("data/steel_energy_processed.csv")

print("Dataset Shape:", df.shape)

# 2. Separate features and target
X = df.drop(columns=["Usage_kWh"])
y = df["Usage_kWh"]

# 3. Identify numerical and categorical columns
categorical_features = ["Load_Type", "day_of_week"]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

# 4. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])

# 6. Define regression models
models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    )
}

results = []

best_model_name = None
best_cv_rmse = float("inf")
best_pipeline = None

# 7. Train and evaluate models
for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # 5-fold cross-validation on training data
    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    cv_rmse_mean = -cv_scores.mean()
    cv_rmse_std = cv_scores.std()

    # Fit on complete training data
    pipeline.fit(X_train, y_train)

    # Predict test data
    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("CV Mean RMSE:", round(cv_rmse_mean, 4))
    print("CV RMSE Std:", round(cv_rmse_std, 4))
    print("Test MAE:", round(mae, 4))
    print("Test RMSE:", round(rmse, 4))
    print("Test R2:", round(r2, 4))

    results.append({
        "Model": name,
        "CV Mean RMSE": cv_rmse_mean,
        "CV RMSE Std": cv_rmse_std,
        "Test MAE": mae,
        "Test RMSE": rmse,
        "Test R2": r2
    })

    # Select best model using CV RMSE
    if cv_rmse_mean < best_cv_rmse:
        best_cv_rmse = cv_rmse_mean
        best_model_name = name
        best_pipeline = pipeline


# 8. Save comparison results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV Mean RMSE"
)

results_df.to_csv(
    "results/energy_baseline_comparison.csv",
    index=False
)

# 9. Save best baseline model
joblib.dump(
    best_pipeline,
    "results/best_energy_baseline.joblib"
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nBest Baseline Model:", best_model_name)
print("Best CV RMSE:", round(best_cv_rmse, 4))

print("\nResults saved successfully!")