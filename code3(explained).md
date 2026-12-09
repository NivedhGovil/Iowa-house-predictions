# Explanation of code3

```
y = np.log1p(train['SalePrice'])
```
Separates the target answer (SalePrice) into y and takes its natural logarithm (log(1 + price)).

House prices are Skewed data( data that doesn't form a balanced, symmetrical bell curve on a graph). Most cost $120k–$250k, while a few cost $700k+. 
Log-transforming puts percentage errors on an equal playing field.

for df in [X, X_test]:: Runs the exact same preparation steps on both X and X_test so their columns stay identical.

.fillna(0) replaces missing basement sizes (NaN) with 0 so the addition doesn't turn into NaN.


df[col] = df[col].astype('category') Converts text columns into Pandas category type. Older workflows converted every category into dozens of 0/1 columns
(get_dummies), which bloated the table to ~280 columns. Marking them as 'category' lets XGBoost group neighborhoods and styles smartly on its own.

model = XGBRegressor(
    n_estimators=3000, learning_rate=0.015, max_depth=3,
    subsample=0.7, colsample_bytree=0.6,
    objective='reg:absoluteerror', enable_categorical=True,
    early_stopping_rounds=50, random_state=0
)

n_estimators=3000: Allows up to 3,000 trees to be built in sequence.
learning_rate=0.015: Shrinks each tree's correction to 1.5% of its full step. Taking tiny, cautious steps instead of giant leaps makes the final combined prediction much more accurate.
max_depth=3: Limits each decision tree to at most 3 levels of yes/no questions. Shallow trees learn general patterns instead of memorizing individual houses.
subsample=0.7: Each tree only looks at a random 70% of the training houses, preventing any single weird house from swaying every tree.
colsample_bytree=0.6: Each tree only gets to use a random 60% of the columns. This forces trees to discover useful backup features (like GarageCars or YearBuilt) instead of relying solely on Qual_x_SF.
objective='reg:absoluteerror': Tells XGBoost that its goal during training is to minimize MAE specifically.
enable_categorical=True: Turns on XGBoost's built-in support for the 'category' columns created in Step 2.
early_stopping_rounds=50: Watches the practice exam (val_X) after every single tree. If the validation error fails to improve for 50 trees in a row, training stops automatically before overfitting begins.


Passing eval_set=[(val_X, val_y)] gives XGBoost the practice exam to grade itself after every tree, while verbose=False hides the 1,000+ lines of progress logs.

val_preds = np.expm1(model.predict(val_X)): Asks the trained trees to predict prices for val_X. 
Because the model learned on log-prices (log1p), np.expm1 (exponential minus 1) reverses the math back into real dollars.
