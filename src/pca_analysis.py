import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# Create results folder
os.makedirs("results", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("data/steel_energy_processed.csv")

X = df.drop(columns=["Usage_kWh"])
y = df["Usage_kWh"]

categorical_features = ["Load_Type", "day_of_week"]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

# 2. Same train-test split as baseline
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

# 3. Load fitted baseline preprocessing pipeline
baseline_pipeline = joblib.load(
    "results/best_energy_baseline.joblib"
)

preprocessor = baseline_pipeline.named_steps["preprocessor"]

X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 4. Standardize processed features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_processed)
X_test_scaled = scaler.transform(X_test_processed)

# 5. Fit PCA using all available components
pca = PCA(
    n_components=X_train_scaled.shape[1]
)

X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("Original Feature Count:", X_train_scaled.shape[1])

# 6. Find components for 95% variance
components_95 = np.argmax(
    cumulative_variance >= 0.95
) + 1

print("\nComponents needed for 95% variance:",
      components_95)

print("Variance captured by 3 components:",
      round(cumulative_variance[2] * 100, 2), "%")

print("Variance captured by 95% components:",
      round(cumulative_variance[components_95 - 1] * 100, 2), "%")

# 7. Scree plot
plt.figure(figsize=(10, 6))

plt.bar(
    range(1, len(explained_variance) + 1),
    explained_variance
)

plt.xlabel("Principal Components")
plt.ylabel("Explained Variance Ratio")
plt.title("PCA Scree Plot")
plt.tight_layout()

plt.savefig("results/pca_scree_plot.png")
plt.close()

# 8. Cumulative explained variance plot
plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="o"
)

plt.axhline(
    y=0.95,
    linestyle="--",
    label="95% Variance"
)

plt.axvline(
    x=components_95,
    linestyle="--",
    label=f"{components_95} Components"
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance")
plt.legend()
plt.tight_layout()

plt.savefig("results/pca_cumulative_variance.png")
plt.close()

# 9. Get original transformed feature names
feature_names = preprocessor.get_feature_names_out()

# 10. Loading heatmap for first 3 components
loadings = pd.DataFrame(
    pca.components_[:3].T,
    index=feature_names,
    columns=["PC1", "PC2", "PC3"]
)

plt.figure(figsize=(10, 8))

plt.imshow(
    loadings,
    aspect="auto",
    cmap="coolwarm"
)

plt.colorbar(label="Loading Value")

plt.xticks(
    range(3),
    ["PC1", "PC2", "PC3"]
)

plt.yticks(
    range(len(feature_names)),
    feature_names
)

plt.title("PCA Loading Heatmap")
plt.tight_layout()

plt.savefig("results/pca_loading_heatmap.png")
plt.close()

# 11. Evaluate Random Forest with 3 components
rf_3 = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)

rf_3.fit(
    X_train_pca[:, :3],
    y_train
)

pred_3 = rf_3.predict(
    X_test_pca[:, :3]
)

rmse_3 = np.sqrt(
    mean_squared_error(y_test, pred_3)
)

r2_3 = r2_score(y_test, pred_3)

# 12. Evaluate Random Forest with 95% variance
rf_95 = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)

rf_95.fit(
    X_train_pca[:, :components_95],
    y_train
)

pred_95 = rf_95.predict(
    X_test_pca[:, :components_95]
)

rmse_95 = np.sqrt(
    mean_squared_error(y_test, pred_95)
)

r2_95 = r2_score(y_test, pred_95)

# 13. Original baseline results
original_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_pipeline.predict(X_test)
    )
)

original_r2 = r2_score(
    y_test,
    baseline_pipeline.predict(X_test)
)

# 14. Compare all three models
comparison = pd.DataFrame([
    {
        "Model": "Original Random Forest",
        "Components": X_train_scaled.shape[1],
        "Test RMSE": original_rmse,
        "Test R2": original_r2
    },
    {
        "Model": "Random Forest - 3 PCA Components",
        "Components": 3,
        "Test RMSE": rmse_3,
        "Test R2": r2_3
    },
    {
        "Model": "Random Forest - 95% PCA Variance",
        "Components": components_95,
        "Test RMSE": rmse_95,
        "Test R2": r2_95
    }
])

comparison.to_csv(
    "results/pca_model_comparison.csv",
    index=False
)

print("\n========== PCA MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# 15. Save PCA artifacts
joblib.dump(
    {
        "preprocessor": preprocessor,
        "scaler": scaler,
        "pca": pca,
        "rf_3": rf_3,
        "rf_95": rf_95,
        "components_95": components_95
    },
    "results/pca_models.joblib"
)

print("\nPCA analysis completed successfully!")
print("Plots and comparison saved in results folder.")