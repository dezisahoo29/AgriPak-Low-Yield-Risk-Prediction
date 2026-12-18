# AgriPak Farms – Low-Yield Risk Prediction

## Project Overview

This project focuses on predicting low-yield risk in agricultural farms using Machine Learning.

The objective is to build a baseline classification model that identifies whether a crop is at risk of low yield based on agricultural and environmental features.

## Dataset Information

- Total records: 50,000
- Total columns: 10
- Target variable: `low_yield_risk`
- Class 0: No low-yield risk
- Class 1: Low-yield risk

### Features

- Region
- Soil Type
- Crop
- Rainfall (mm)
- Temperature (°C)
- Fertilizer Used
- Irrigation Used
- Weather Condition
- Days to Harvest

## Data Cleaning

The original dataset was inspected before preprocessing.

Findings:

- No missing values were found.
- No duplicate records were found.
- Categorical values were stripped of extra whitespace.
- Numerical and categorical columns were retained in their original roles.
- The original dataset was not overwritten.

Since the dataset contained no missing values or duplicate records, no imputation or duplicate removal was required.

## Target Distribution

| Class | Records | Percentage |
|---|---:|---:|
| 0 – No Low-Yield Risk | 32,500 | 65% |
| 1 – Low-Yield Risk | 17,500 | 35% |

## Train-Test Split

The dataset was divided using a stratified 80:20 split.

- Training records: 40,000
- Testing records: 10,000
- Random state: 42
- Stratification: Enabled

The original class distribution was maintained in both subsets.

## Machine Learning Model

Logistic Regression was selected as the baseline classification model.

### Preprocessing Techniques

- One-Hot Encoding for categorical features.
- Standard Scaling for numerical features.
- Scikit-learn Pipeline to combine preprocessing and model training.

The preprocessing pipeline was fitted using training data only.

## Baseline Model Performance

Evaluation was performed on the held-out test dataset.

| Metric | Score |
|---|---:|
| Accuracy | 91.87% |
| Precision | 88.84% |
| Recall | 87.80% |
| F1-Score | 88.32% |

### Confusion Matrix

```text
[[6114  386]
 [ 427 3073]]
```

## Feature Correlation and Leakage Check

Feature correlations with the target variable were calculated using Pearson correlation.

### Strongest Correlations

| Feature | Correlation |
|---|---:|
| rainfall_mm | -0.636409 |
| fertilizer_used | -0.334198 |
| irrigation_used | -0.266189 |
| temperature_c | -0.068506 |
| days_to_harvest | 0.002660 |

### Leakage Findings

No feature had an absolute correlation greater than 0.90 with the target variable.

Therefore, no feature was flagged by the correlation-based leakage screening.

Note: Correlation alone cannot establish whether a feature causes data leakage. Feature availability and timing should also be checked before deployment.

## Project Structure

```text
AgriPak-Low-Yield-Risk-Prediction/
│
├── data/
│   └── .gitkeep
│
├── notebooks/
│   └── .gitkeep
│
├── src/
│   ├── preprocess.py
│   ├── train_baseline.py
│   └── leakage_check.py
│
├── README.md
├── LICENSE
├── requirements.txt
└── .gitignore
```

## Installation

Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn
```

## How to Run

Run the following commands from the project root directory:

### 1. Preprocess the dataset

```bash
python src/preprocess.py
```

### 2. Train the baseline model

```bash
python src/train_baseline.py
```

### 3. Perform leakage screening

```bash
python src/leakage_check.py
```

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Logistic Regression
- One-Hot Encoding
- Standard Scaling

## Conclusion

A Logistic Regression baseline model was developed for low-yield risk prediction.

The model achieved 91.87% accuracy and an F1-score of 88.32% on the test dataset.

Feature correlation screening did not identify any feature with an absolute correlation above 0.90.

This project establishes a reproducible baseline for further agricultural risk prediction experiments.


## Week 2 – Model Comparison Using Cross-Validation

### Objective
The objective was to compare five machine learning models using Stratified 5-Fold Cross-Validation and select the most suitable model for low-yield risk prediction.

### Models Evaluated
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. Support Vector Machine (SVM)

### Cross-Validation and Test Results

| Model | CV Accuracy (Mean ± Std) | CV Precision (Mean ± Std) | CV Recall (Mean ± Std) | CV F1 (Mean ± Std) | Test Accuracy | Test Precision | Test Recall | Test F1 |
|---|---|---|---|---|---:|---:|---:|---:|
| Logistic Regression | 0.9208 ± 0.0025 | 0.8935 ± 0.0033 | 0.8785 ± 0.0073 | 0.8859 ± 0.0039 | 0.9187 | 0.8884 | 0.8780 | 0.8832 |
| Decision Tree | 0.8825 ± 0.0042 | 0.8294 ± 0.0043 | 0.8363 ± 0.0119 | 0.8328 ± 0.0068 | 0.8814 | 0.8245 | 0.8400 | 0.8322 |
| Random Forest | 0.9147 ± 0.0029 | 0.8902 ± 0.0034 | 0.8629 ± 0.0095 | 0.8763 ± 0.0048 | 0.9155 | 0.8908 | 0.8646 | 0.8775 |
| Gradient Boosting | 0.9193 ± 0.0024 | 0.8886 ± 0.0062 | 0.8799 ± 0.0070 | 0.8842 ± 0.0034 | 0.9183 | 0.8872 | 0.8783 | 0.8827 |
| Support Vector Machine | 0.9210 ± 0.0026 | 0.8948 ± 0.0035 | 0.8774 ± 0.0075 | 0.8860 ± 0.0041 | 0.9194 | 0.8909 | 0.8771 | 0.8840 |

### Selected Project Model: Gradient Boosting

Gradient Boosting was selected because recall is particularly important for low-yield risk prediction. Missing a field that genuinely has low-yield risk could lead to financial losses for the farm.

Gradient Boosting achieved:
- Cross-validation recall: 87.99%
- Test recall: 87.83%
- Cross-validation F1-score: 88.42%
- Test F1-score: 88.27%
- Test accuracy: 91.83%

Although Support Vector Machine achieved the highest cross-validation F1-score (88.60%), Gradient Boosting achieved the highest cross-validation recall (87.99%). Therefore, Gradient Boosting is selected based on the priority of identifying more genuinely at-risk fields.

### Cross-Validation vs Test Performance

The cross-validation and test results are close for all five models. Gradient Boosting achieved 91.93% cross-validation accuracy and 91.83% test accuracy. This indicates consistent performance without a strong disagreement between the two evaluations.

### Results File

The complete comparison table is saved at:

`results/model_comparison.csv`

## Week 3 – Steel Industry Energy Consumption Prediction

### Objective

The objective of this task was to predict industrial energy consumption using Machine Learning, apply Principal Component Analysis (PCA) for dimensionality reduction, and develop an interactive Flask dashboard.

### Dataset Information

- Dataset: Steel Industry Energy Consumption
- Original records: 35,040
- Original columns: 11
- Target variable: `Usage_kWh`
- Dataset period: January 2018 – December 2018

### Data Preprocessing

The following preprocessing operations were performed:

- Converted the date column into datetime format.
- Extracted hour, day of week, month, and weekend information.
- Created a Power Factor Ratio feature.
- Removed the original date column and redundant date-related columns.
- Removed `CO2(tCO2)` because of its strong correlation with the target, to avoid potential target leakage.
- Applied One-Hot Encoding to categorical features.
- Applied Standard Scaling to numerical features.
- Used an 80:20 train-test split with random state 42.

The processed dataset contains 35,040 records and 12 columns, including the target.

### Baseline Regression Models

Four regression algorithms were evaluated:

1. Linear Regression
2. Ridge Regression
3. Decision Tree Regressor
4. Random Forest Regressor

Models were compared using 5-Fold Cross-Validation RMSE and test-set MAE, RMSE, and R².

### Baseline Model Results

| Model | CV Mean RMSE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 7.894334 | 5.621509 | 8.012634 | 0.943520 |
| Ridge Regression | 7.894400 | 5.617230 | 8.012871 | 0.943516 |
| Decision Tree | 1.462677 | 0.514429 | 1.260189 | 0.998603 |
| Random Forest | 0.900843 | 0.260637 | 0.763194 | 0.999488 |

### Selected Baseline Model: Random Forest

Random Forest was selected because it achieved the lowest cross-validation RMSE and the best test-set performance.

- CV Mean RMSE: 0.900843
- Test MAE: 0.260637
- Test RMSE: 0.763194
- Test R²: 0.999488

### Principal Component Analysis (PCA)

PCA was applied after preprocessing and standardizing the transformed features.

- Total transformed features: 19
- Variance explained by first 3 components: 49.65%
- Components required to retain at least 95% variance: 11
- Variance explained by 11 components: 95.59%

The analysis included:
- Scree plot
- Cumulative explained variance plot
- PCA loading heatmap

### PCA Model Comparison

The selected Random Forest model was evaluated using the original features and PCA-transformed features.

| Model | Components | RMSE | R² Score |
|---|---:|---:|---:|
| Original Random Forest | 19 | 0.763194 | 0.999488 |
| Random Forest – 3 PCA | 3 | 8.491298 | 0.936570 |
| Random Forest – 95% PCA | 11 | 4.661849 | 0.980881 |

### PCA Conclusion

The original Random Forest model achieved the best predictive performance.

PCA reduced the feature dimensions from 19 to 3 or 11, but increased prediction error. The 11-component model retained 95.59% of the variance and provided a useful dimensionality reduction.

The original model is recommended when prediction accuracy is the highest priority. The 11-component PCA model may be considered when reducing input dimensions is more important.

### Flask Dashboard

An interactive web application was developed using Flask.

The application includes three main pages:

- Home (`/`) – Project introduction.
- Dashboard (`/dashboard`) – Energy consumption visualizations.
- Prediction (`/predict`) – Energy consumption prediction using user inputs.

### Dashboard Visualizations

The dashboard displays:

1. Hourly Energy Consumption
2. Energy Consumption by Load Type
3. Feature Correlation Heatmap

### Prediction System

Users can enter industrial parameters through a web form to obtain predicted energy consumption in kWh.

The application loads the saved Random Forest model pipeline using Joblib and performs predictions through Flask.

### Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Flask
- HTML and CSS
- Joblib
- PCA

### How to Run the Flask Application

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:5000/
```

Dashboard:

```text
http://127.0.0.1:5000/dashboard
```

Prediction:

```text
http://127.0.0.1:5000/predict
```

### Deployment
### Deployment Status: Successfully Deployed

Platform: Render

Live Application:
https://agripak-low-yield-risk-prediction.onrender.com

Deployment Status: Live

Features Tested:
- Home Page
- Energy Analytics Dashboard
- Energy Consumption Prediction
- Live prediction using the deployed Random Forest model

Deployment Model:
Lightweight Random Forest Regressor (30 trees)

Model Test RMSE: 0.7972
Model Test R² Score: 0.999441

### Task 3 Conclusion

This task involved developing a complete machine learning workflow for industrial energy consumption prediction, including data preprocessing, regression model comparison, PCA-based dimensionality reduction, visualization, and Flask application development.

The original Random Forest model achieved an RMSE of 0.763194 and an R² score of 0.999488, making it the best-performing model in the experiment.