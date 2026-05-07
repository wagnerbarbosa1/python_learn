from sklearn.metrics import root_mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score, mean_squared_error
import pandas as pd
import numpy as np


df = pd.read_csv("/home/wagner-barbosa/Python_Learn/output_chronos_formated/df_chronos_tiny_27_03_2026.csv")
#df['ytrue'] = df['ytrue'].astype(str).str.replace('[', '').str.replace(']', '').astype(float)
#df['yhat'] = df['yhat'].astype(str).str.replace('[', '').str.replace(']', '').astype(float)
rmse = np.sqrt(mean_squared_error(y_true=df['ytrue'], y_pred=df['yhat']))
print(rmse)