import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, mean_squared_error

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Mlforecast/Tests/Teste_2_RF_RD_XGB_ALGBM.csv")


for i in range(len(df)):
    ytrue_last = df.iloc[i, 4]
    yhat_last = df.iloc[i, 5]

    rmse = np.sqrt(mean_squared_error(ytrue_last, yhat_last))
    mae = mean_absolute_error(ytrue_last, yhat_last)
    mape = mean_absolute_percentage_error(ytrue_last, yhat_last)
    r2 = r2_score(ytrue_last, yhat_last)

print(rmse, mae, mape, r2)