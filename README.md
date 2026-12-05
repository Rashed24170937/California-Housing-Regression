# California Housing Price Prediction (OLS, Ridge, Lasso)

Predicting district-level median house values with linear regression models.

## What is inside
- `California_Housing_Regression.ipynb`: the full analysis with outputs and plots
- `Task_2_Required_Dataset_starter_file.csv`: the dataset (20,640 rows, 10 columns, 1990 census)

## Steps
1. Median imputation for missing `total_bedrooms`
2. Ratio and interaction features
3. Correlation heatmap and VIF for multicollinearity
4. Standard scaling and one-hot encoding
5. OLS, plus Ridge and Lasso tuned with `GridSearchCV`
6. Predicted vs actual and residual analysis

## Results (test set)
| Model | RMSE | MAE | R² |
|---|---|---|---|
| OLS | 68,845 | 49,459 | 0.638 |
| Ridge | 68,944 | 49,427 | 0.637 |
| Lasso | 68,937 | 49,427 | 0.637 |

The three models perform almost the same. The target is capped at 500,001, so errors are much larger for expensive districts.

## How to run
Open the notebook in Google Colab or Jupyter, keep the CSV in the same folder, and run all cells.

Requires: numpy, pandas, matplotlib, seaborn, scikit-learn
