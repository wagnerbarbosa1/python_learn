import pandas as pd

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/output_ytrue_yhat_oficial/results_chronos-2026-04-06-22-30-02.csv")
df_y = pd.read_csv("/home/wagner-barbosa/Python_Learn/Projects/MOIRAI/standardized_dataset.csv")
#df = df.drop(columns=["unique_id" ,"Unnamed: 0"])
#df = df.rename(columns={"ds" : "timestamp"})
#df.to_csv("dataset_bala.csv", index=False)
df['timestamp'] = df_y.iloc[560:, 0].reset_index(drop=True)

#df['ytrue'] = df['ytrue'].astype(str).str.replace('[', '').str.replace(']', '').astype(float)
#df['yhat'] = df['yhat'].astype(str).str.replace('[', '').str.replace(']', '').astype(float)


df.to_csv("df_chronos2_w_covariates_w_lags7.csv", index=False)