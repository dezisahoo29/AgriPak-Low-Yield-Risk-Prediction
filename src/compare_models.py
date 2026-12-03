import os
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# 1. Load existing datasets
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

target = "low_yield_risk"

X_train = train_df.drop(columns=[target])
y_train = train_df[target]

X_test = test_df.drop(columns=[target])
y_test = test_df[target]


# 2. Identify numerical and categorical columns
numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()


# 3. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)


# 4. Define five models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    ),

    "Support Vector Machine": LinearSVC(
        random_state=42,
        max_iter=5000
    )
}


# 5. Stratified 5-Fold Cross-Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

results = []

print("\nWEEK 2: MODEL COMPARISON")
print("=" * 60)


# 6. Train, cross-validate and test each model
for name, model in models.items():

    print(f"\nEvaluating: {name}")

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    # Cross-validation results
    cv_accuracy_mean = cv_results["test_accuracy"].mean()
    cv_accuracy_std = cv_results["test_accuracy"].std()

    cv_precision_mean = cv_results["test_precision"].mean()
    cv_precision_std = cv_results["test_precision"].std()

    cv_recall_mean = cv_results["test_recall"].mean()
    cv_recall_std = cv_results["test_recall"].std()

    cv_f1_mean = cv_results["test_f1"].mean()
    cv_f1_std = cv_results["test_f1"].std()

    # Fit on the complete training set
    pipeline.fit(X_train, y_train)

    # Evaluate on the separate test set
    predictions = pipeline.predict(X_test)

    test_accuracy = accuracy_score(y_test, predictions)
    test_precision = precision_score(
        y_test, predictions, zero_division=0
    )
    test_recall = recall_score(
        y_test, predictions, zero_division=0
    )
    test_f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Model": name,

        "CV Accuracy Mean": cv_accuracy_mean,
        "CV Accuracy Std": cv_accuracy_std,

        "CV Precision Mean": cv_precision_mean,
        "CV Precision Std": cv_precision_std,

        "CV Recall Mean": cv_recall_mean,
        "CV Recall Std": cv_recall_std,

        "CV F1 Mean": cv_f1_mean,
        "CV F1 Std": cv_f1_std,

        "Test Accuracy": test_accuracy,
        "Test Precision": test_precision,
        "Test Recall": test_recall,
        "Test F1": test_f1
    })

    print(f"CV Accuracy: {cv_accuracy_mean:.4f} "
          f"+/- {cv_accuracy_std:.4f}")
    print(f"CV Precision: {cv_precision_mean:.4f}")
    print(f"CV Recall: {cv_recall_mean:.4f}")
    print(f"CV F1: {cv_f1_mean:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test F1: {test_f1:.4f}")


# 7. Save comparison results
results_df = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(results_df.round(4).to_string(index=False))

print("\nResults saved to results/model_comparison.csv")