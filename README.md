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
│   ├── crop_data.csv
│   ├── train.csv
│   └── test.csv
│
├── src/
│   ├── preprocess.py
│   ├── train_baseline.py
│   └── leakage_check.py
│
├── notebooks/
│
├── README.md
├── LICENSE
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