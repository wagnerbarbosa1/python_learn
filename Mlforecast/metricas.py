from sklearn.metrics import root_mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score
import pandas as pd

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/output_ytrue_yhat_oficial/results_chronos-2026-04-06-22-23-12.csv")


RMSE1 = root_mean_squared_error(df['ytrue'], df['yhat'])
MAE1 = mean_absolute_error(df['ytrue'], df['yhat'])
MAPE1 = mean_absolute_percentage_error(df['ytrue'], df['yhat'])
R21 = r2_score(df['ytrue'], df['yhat'])

print(RMSE1, MAE1, MAPE1, R21)