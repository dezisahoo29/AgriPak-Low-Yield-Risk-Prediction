# Dimensionality Reduction Using PCA

## 1. Objective
The objective was to reduce the dimensionality of the Steel Industry Energy Consumption dataset using Principal Component Analysis (PCA) while evaluating its effect on energy consumption prediction.

## 2. Original Model
Random Forest Regressor was selected as the baseline model based on its lowest 5-fold cross-validation RMSE of 0.9008.

Original model performance:
- Test RMSE: 0.7632
- Test R²: 0.9995
- Number of features: 19

## 3. PCA Analysis
PCA was applied after standardizing the training features. The scaler and PCA transformations were fitted only on training data to prevent data leakage.

Results:
- Original features: 19
- Components capturing 95% variance: 11
- Variance captured by first 3 components: 49.65%
- Variance captured by 11 components: 95.59%

## 4. Model Comparison

| Model | Components | RMSE | R² |
|---|---:|---:|---:|
| Original Random Forest | 19 | 0.7632 | 0.9995 |
| PCA – 3 Components | 3 | 8.4701 | 0.9369 |
| PCA – 95% Variance | 11 | 4.6665 | 0.9808 |

## 5. Observations
The original Random Forest achieved the best prediction performance. PCA with three components resulted in a significant increase in prediction error because these components retained only 49.65% of the variance.

PCA retaining 95.59% variance reduced the feature count from 19 to 11, but its prediction performance was still lower than the original model.

## 6. Recommendation
The original Random Forest is recommended when prediction accuracy is the primary requirement.

PCA with 11 components may be considered when reducing feature dimensionality and storage requirements is important. However, the loss in prediction performance should be considered before deployment.

For memory-constrained devices, PCA can reduce the number of model input dimensions, although its transformation and storage costs must also be considered.