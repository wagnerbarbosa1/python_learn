import pandas as pd

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/datasets/dataset_all_features_engineering.csv")
df_timestmap = pd.read_csv("/home/wagner-barbosa/Python_Learn/Projects/CHRONOS/dataset_no_lags_chronos_id.csv")
#df_y = pd.read_csv("/home/wagner-barbosa/Python_Learn/Projects/MOIRAI/standardized_dataset.csv")
#df = df.drop(columns=["unique_id" ,"Unnamed: 0"])
#df = df.rename(columns={"ds" : "timestamp"})
#df.to_csv("dataset_bala.csv", index=False)
#df['timestamp'] = df_y.iloc[560:, 0].reset_index(drop=True)
#df['ytrue'] = df['ytrue'].astype(str).str.replace('[', '').str.replace(']', '').astype(float)
#df['yhat'] = df['yhat'].astype(str).str.replace('[', '').str.replace(']', '').astype(float)

df = df.drop(columns=["temperature_2m_previsao_median",
                      "temperature_2m_mean", "temperature_2m_previsao_std", "temperature_2m_median", "is_carnival", "is_weekend",
                      "is_school_recess", 
                      #"volume_lag_7", 
                      "temperature_2m_std", "shortwave_radiation_previsao_mean", "year", "precipitation_previsao_median",
                      "dayofyear_sin", "dayofyear_cos",
                      "shortwave_radiation_previsao_median", "precipitation_previsao_std", "precipitation_std", "shortwave_radiation_median",
                      "precipitation_previsao_mean",
                      "month_sin","month_cos",
                      "shortwave_radiation_std", "precipitation_mean", "shortwave_radiation_mean", "volume_lag_1"])
df["unique_id"] = "series_1"
#df = pd.merge(df, df_timestmap["timestamp"], how='outer', on='x1')
df["timestamp"] = df_timestmap["timestamp"]

df.to_csv("df_chronos2_N_covariates_no_repeat.csv", index=False)