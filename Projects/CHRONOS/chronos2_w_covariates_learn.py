import pandas as pd
from chronos import Chronos2Pipeline, ChronosPipeline
import numpy as np
import torch
import os
import datetime
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score



class ExpandingWindow:
    def __init__(self, n_samples, trainw, testw):
        self.n_samples = n_samples
        self.trainw = trainw
        self.testw = testw

        self.n_splits = np.ceil((self.n_samples - self.trainw) / testw)

        assert n_samples != self.trainw
        assert self.testw > 0

    def split(self, X, y=None, groups=None):
        for i, k in enumerate(range(self.trainw, self.n_samples, self.testw)):
            #           k é o conjunto de treinamento
            trainidxs = slice(0, k)
            testidxs = slice(k, k + self.testw)

            if i + 1 == self.n_splits:
                testidxs = slice(k, self.n_samples)

            yield trainidxs, testidxs

            if i + 1 == self.n_splits:
                break

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits
    
df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Projects/CHRONOS/dataset_no_lags_chronos_id.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-t5-large",
    device_map="cuda",
    torch_dtype=torch.bfloat16 #é um tipo bom para IA porque representa grandes escalas sem usar tanta memoria quanto float32
)

expanding_window_test = ExpandingWindow(
    n_samples=len(df),
    trainw= 385, #o tamanho da janela inicial
    testw=2, #teste e passo
)

resultsEW_val = dict(ytrue0=[], ytrue1=[], yhat0=[], yhat1=[])
print("Start Expanding Window")

for i, (trainidxs, testidxs) in enumerate(expanding_window_test.split(df)):
    # Dados de treino
    context_df = df[trainidxs] 

    # Dados de validaçãok
    y_t = df[testidxs]
    context_future = y_t.drop("water_produced", axis=1)

    predictions = pipeline.predict_df(
        context_df,
        id_column="unique_id", #identificador de série temporal, se igual p/ todas as linhas então todas as linhas pertencem a mesma serie temporal
        future_df=context_future, #covariates futuras
        timestamp_column="timestamp",
        batch_size=1, #o tamanho do batch são quantas séries ele vai prever.
        quantile_levels=[0.1, 0.5, 0.9],
        prediction_length=len(y_t),
        target="water_produced"
)

    median = np.array(predictions["0.5"])
    ytrue = y_t["water_produced"]
    resultsEW_val["ytrue0"].append(ytrue.iloc[0]) #append adiciona os valores em blocos (tanto faz se é string, macaco, banana)

    if len(median) == 1:
        resultsEW_val["yhat0"].append(median[0])
        resultsEW_val["yhat1"].append(np.nan)
        resultsEW_val["ytrue1"].append(np.nan)
        print(f"{i}\nEnd Expanding Window\n")
        break
    
    resultsEW_val["ytrue1"].append(ytrue.iloc[1])
    resultsEW_val["yhat0"].append(median[0])
    resultsEW_val["yhat1"].append(median[1])

    print(i)


df_result = pd.DataFrame(resultsEW_val)

rmse0 = round(np.sqrt(mean_squared_error(df_result["ytrue0"], df_result["yhat0"])), 2)
mae0 = round(mean_absolute_error(df_result["ytrue0"], df_result["yhat0"]), 2)
mape0 = round(mean_absolute_percentage_error(df_result["ytrue0"], df_result["yhat0"]), 2)
r20 = round(r2_score(df_result["ytrue0"], df_result["yhat0"]), 2)

rmse1 = round(np.sqrt(mean_squared_error(df_result["ytrue1"].dropna(), df_result["yhat1"].dropna())), 2)
mae1 = round(mean_absolute_error(df_result["ytrue1"].dropna(), df_result["yhat1"].dropna()), 2)
mape1 = round(mean_absolute_percentage_error(df_result["ytrue1"].dropna(), df_result["yhat1"].dropna()), 2)
r21 = round(r2_score(df_result["ytrue1"].dropna(), df_result["yhat1"].dropna()), 2)

print("RMSE : ", rmse0)
print("R2 : ", r20)
print("MAE : ", mae0)
print("MAPE : ", mape0)

print("\nRMSE : ", rmse1)
print("R2 : ", r21)
print("MAE : ", mae1)
print("MAPE : ", mape1)

# Data e hora atuais
current_time = datetime.datetime.now()

# Formatação data e hora
timestamp = current_time.strftime("%Y-%m-%d-%H-%M-%S")

# diretórios
output_dir = "chronos_metrics_directory"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

metrics_file = os.path.join(output_dir, f"metrics_chronos_{timestamp}.csv")

with open(metrics_file, "w") as f: #with garante que eu abra e feche o arquivo
    f.write("model,rmse0,mae0,mape0,r20,rmse1,mae1,mape1,r21,split\n")

# CSV com ytrue e yhat
output_dir2 = "chronos_forecast_yhat_ytrue"
if not os.path.exists(output_dir2):
    os.makedirs(output_dir2)

values_file = os.path.join(output_dir2, f"results_chronos_{timestamp}.csv")

with open(values_file, "w") as f:
    f.write("model,ytrue,yhat\n")  # Cabeçalho do CSV

# Salva as metricas
with open(metrics_file, "a") as f:
    f.write(f"CHRONOS-EW,{rmse0},{mae0},{mape0},{r20},{rmse1},{mae1},{mape1},{r21},test\n")

df_result.to_csv(values_file, index=False)
