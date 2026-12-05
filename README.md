# California Housing Price Prediction (OLS, Ridge, Lasso)

Predicting the median house value of California districts with linear regression, and comparing whether regularisation improves on ordinary least squares.

## Files
| File | Description |
|---|---|
| `California_Housing_Regression.ipynb` | Full analysis with outputs and plots |
| `Task_2_Required_Dataset_starter_file.csv` | Dataset: 20,640 districts, 10 columns (1990 census) |
| `README.md` | Project summary |

## Data
Target: `median_house_value`. Inputs include location, housing age, rooms, bedrooms, population, households, median income and `ocean_proximity`. Only `total_bedrooms` has missing values (207).

## Workflow
1. Load and explore the data
2. Add ratio features (rooms and population per household, bedrooms per room) and income interaction features
3. Split into 80% training and 20% test data
4. Check correlation (heatmap) and multicollinearity (VIF)
5. Median imputation, standard scaling and one-hot encoding inside a pipeline
6. Fit OLS, and tune Ridge and Lasso with `GridSearchCV` (5-fold)
7. Compare models and analyse residuals

## Results
| Model | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| OLS | 67,675 | 68,845 | 49,459 | 0.638 |
| Ridge (L2) | 67,659 | 68,944 | 49,427 | 0.637 |
| Lasso (L1) | 67,661 | 68,937 | 49,427 | 0.637 |

Best alpha: Ridge 38.57, Lasso 100.

## Observations
- The three models perform almost the same, so there is no clear winner.
- Median income is the strongest predictor.
- Regularisation shrank the unstable `ISLAND` coefficient (only 5 rows); Lasso removed it.

## Limitations
- House values are capped at 500,001, so errors are much larger for expensive districts.
- Ridge gives a few negative predictions.
- Residual spread is uneven, so linear model assumptions are only partly met.
- The data is from 1990 and does not reflect current prices.

## Future work
Log-transform the target, treat capped rows separately, and compare with tree-based models.

## How to run
1. Open the notebook in Google Colab or Jupyter
2. Put the CSV in the same folder (in Colab, upload it in the Files panel)
3. Choose **Run all**

## Tools
Python, Pandas, NumPy, scikit-learn, Seaborn, Matplotlib

## Author
**Rashed Al Hasan**
Computer Science & Engineering undergraduate, Hangzhou Dianzi University

GitHub: https://github.com/Rashed24170937
