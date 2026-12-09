import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


iowa_file_path = 'train.csv'
data = pd.read_csv(iowa_file_path)
print(data.describe())


data["HouseAge"] = data["YrSold"] - data["YearBuilt"]


y = data.SalePrice
X = data.drop(columns=["SalePrice", "Id"])
