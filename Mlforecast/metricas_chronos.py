from sklearn.metrics import root_mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score, mean_squared_error
import pandas as pd
import numpy as np


df = pd.read_csv("/home/wagner-barbosa/Python_Learn/chronos_forecast_yhat_ytrue/results_chronos_2026-05-21-22-01-30.csv")
#df['ytrue'] = df['ytrue'].astype(str).str.replace('[', '').str.replace(']', '').astype(float)
#df['yhat'] = df['yhat'].astype(str).str.replace('[', '').str.replace(']', '').astype(float)
desvio_padrao = np.std(df['yhat0'] - df['ytrue0'])
desvio_padrao2 = np.std(df['yhat1'] - df['ytrue1'])
print(desvio_padrao)
print(desvio_padrao2)