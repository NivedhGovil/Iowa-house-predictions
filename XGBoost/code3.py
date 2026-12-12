import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor # Imports the XGBoost regression model, a gradient-boosted decision tree algorithm used to predict continuous values.

# 1. Load data
train_data = pd.read_csv('train.csv')
test_data = pd.read_csv('test.csv')

# NEW: Remove the 2 massive outlier houses that skew predictions
train_data = train_data[train_data['GrLivArea'] < 4000] # Filters out houses with a above-ground living area (GrLivArea) of 4,000 square feet or more. 

# 2. Log-transform target
y = np.log1p(train_data.SalePrice)

# 3. Combine and add 3 simple high-value features
X_all = pd.concat([
    train_data.drop(['Id', 'SalePrice'], axis=1),
    test_data.drop(['Id'], axis=1),
])
X_all['HouseAge'] = X_all['YrSold'] - X_all['YearBuilt']
X_all['TotalSF'] = (
    X_all['TotalBsmtSF'].fillna(0) + X_all['1stFlrSF'] + X_all['2ndFlrSF']
)
X_all['TotalBath'] = (
    X_all['FullBath']
    + (0.5 * X_all['HalfBath'])
    + X_all['BsmtFullBath'].fillna(0)
    + (0.5 * X_all['BsmtHalfBath'].fillna(0))
)

# Convert text columns to numbers
X_all = pd.get_dummies(X_all)

X = X_all.iloc[: len(train_data)]
X_test = X_all.iloc[len(train_data) :]

# 4. Validate locally
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

# NEW: Optimize directly for MAE + prevent overfitting with subsample/colsample
iowa_model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.02,
    max_depth=4,
    subsample=0.7,
    colsample_bytree=0.7,
    objective='reg:absoluteerror',
    random_state=0,
)
iowa_model.fit(train_X, train_y)

val_preds = np.expm1(iowa_model.predict(val_X))
mae = mean_absolute_error(val_preds, np.expm1(val_y))
print(f'Validation MAE: {mae:.2f}')

# 5. Train on 100% of data and save submission
iowa_model.fit(X, y)
test_preds = np.expm1(iowa_model.predict(X_test))

