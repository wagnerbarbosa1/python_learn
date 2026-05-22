import pandas as pd

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/datasets/df_chronos2_10_covariates_no_repeat.csv")
df_forecast = pd.read_csv("/home/wagner-barbosa/Python_Learn/chronos_forecast_yhat_ytrue/results_chronos_2026-05-21-22-01-30.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

timestamp = df.loc[
    df["timestamp"]>= "2024-06-29", "timestamp"
].reset_index(drop=True)

df_forecast["timestamp"] = timestamp
df_forecast.to_csv("testando.csv", index=False)
