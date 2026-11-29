import pandas as pd
from scikit.ensemble import RanndomForestRegressor
from scikit.metrics import mean_absolute_error
from scikit.model_selection import train_test_split

iowa_file_path = 'train.csv'
data = pd.read_csv('iowa_file_path')
data.describe