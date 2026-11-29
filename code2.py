import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

iowa_file_path = 'train.csv'
data = pd.read_csv('iowa_file_path')
data.describe
y = data.SalePrice

features = [
    'MSSubClass', 'LotArea', 'OverallQual', 'OverallCond',
    'YearBuilt', 'YearRemodAdd', '1stFlrSF', '2ndFlrSF',
    'LowQualFinSF', 'GrLivArea', 'FullBath', 'HalfBath',
    'BedroomAbvGr', 'KitchenAbvGr', 'TotRmsAbvGrd', 'Fireplaces',
    'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch',
    'ScreenPorch', 'PoolArea', 'MiscVal', 'MoSold', 'YrSold'
]

X = data[features]

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

iowa_model = RandomForestRegressor(random_state=0)

iowa_model.fit(train_X, train_y)

iowa_model_predictions = iowa_model(val_X)

mae = mean_absolute_error(iowa_model_predictions, val_y)
print(mae)