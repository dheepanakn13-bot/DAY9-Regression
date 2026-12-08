# Day 9 - Machine Learning I: Regression with Scikit-learn

## Aim
To train a regression model using Scikit-learn to predict numerical values and evaluate its performance using MAE, MSE, RMSE and R-squared.

## Concepts Covered
1. Features (X) and Target (y)
2. Train/Test Split
3. Linear Regression
4. Polynomial Regression
5. Model Training using fit() and Prediction using predict()
6. Evaluation Metrics - MAE, MSE, RMSE and R-squared
7. Overfitting and Underfitting
8. Baseline Model Comparison

## Dataset
Scikit-learn built-in Diabetes dataset.

## Algorithms Used
- Linear Regression
- Polynomial Regression
- Dummy Regressor (Baseline Model)

## Libraries Used
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Implementation
The dataset is divided into training and testing sets. Linear Regression and Polynomial Regression models are trained using the training data. Their predictions are evaluated using MAE, MSE, RMSE and R-squared. The models are compared with a baseline model.

## Execution
```bash
py -m pip install pandas scikit-learn matplotlib
py regression.py
```

## Output
- Regression model evaluation metrics.
- Baseline model performance.
- Best model identification.
- Actual vs Predicted values scatter plot.

## Result
Successfully implemented Linear Regression and Polynomial Regression using Scikit-learn and evaluated their performance using regression metrics.