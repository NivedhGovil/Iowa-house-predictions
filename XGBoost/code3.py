from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor 

# 1. Load data & remove huge house outliers
data_dir = Path(__file__).resolve().parents[1] / 'data'
train = pd.read_csv(data_dir / 'train.csv')
test = pd.read_csv(data_dir / 'test.csv')
train = train[train['GrLivArea'] < 4000] # Removes house data which is more that 4000 sq. ft. 

y = np.log1p(train['SalePrice']) 
X = train.drop(['Id', 'SalePrice'], axis=1) # removes Id and SalePrice columns, not rows and stores in an innput table. 
X_test = test.drop(['Id'], axis=1) # Creates the test input table with the same columns as X. 

# 2. Add 2 key features & convert text to categories
for df in [X, X_test]:
    df['TotalSF'] = df['TotalBsmtSF'].fillna(0) + df['1stFlrSF'] + df['2ndFlrSF']
    df['Qual_x_SF'] = df['OverallQual'] * df['TotalSF']
    for col in df.select_dtypes(include=['object', 'string']).columns: # Finds all text columns (like Neighborhood = 'CollgCr' or HouseStyle = '2Story').
        df[col] = df[col].astype('category') 

# 3. Train with early stopping & predict
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

model = XGBRegressor(
    n_estimators=3000, learning_rate=0.015, max_depth=3,
    subsample=0.7, colsample_bytree=0.6,
    objective='reg:absoluteerror', enable_categorical=True,
    early_stopping_rounds=50, random_state=0
)
model.fit(train_X, train_y, eval_set=[(val_X, val_y)], verbose=False)

val_preds = np.expm1(model.predict(val_X))
print(f'Validation MAE: {mean_absolute_error(val_preds, np.expm1(val_y)):.2f}')

# 4. Fit on all data with best tree count
model.set_params(n_estimators=model.best_iteration + 1, early_stopping_rounds=None) # best_iteration is 0-indexed, so best tree is the one of lowest mae + 1
model.fit(X, y)
test_preds = np.expm1(model.predict(X_test)) # reverses exponenetial plus 1 to give exponential minus 1
