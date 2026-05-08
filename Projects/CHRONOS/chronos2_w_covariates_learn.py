import pandas as pd
from chronos import Chronos2Pipeline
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
            #           k provavelmente é o conjunto de treinamento, 365 ou 730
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

# Data e hora atuais
current_time = datetime.datetime.now()

# Formatação data e hora
timestamp = current_time.strftime("%Y-%m-%d-%H-%M-%S")

# diretórios
output_dir = "output_oficial"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

metrics_file = os.path.join(output_dir, f"metrics-chronos_{timestamp}.csv")

with open(metrics_file, "w") as f: #with garante que eu abra e feche o arquivo
    f.write("model,rmse,mae,mape,r2,split\n")

# CSV com ytrue e yhat
output_dir2 = "output_ytrue_yhat_oficial"
if not os.path.exists(output_dir2):
    os.makedirs(output_dir2)

values_file = os.path.join(output_dir2, f"results_chronos-{timestamp}.csv")

with open(values_file, "w") as f:
    f.write("model,ytrue,yhat\n")  # Cabeçalho do CSV

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cuda",
    torch_dtype=torch.bfloat16 #é um tipo bom para IA porque representa grandes escalas sem usar tanta memoria quanto float32
)

expanding_window_test = ExpandingWindow(
    n_samples=len(df),
    trainw= 7560, #o tamanho da janela inicial
    testw=2, #teste e passo
)

best_rmse_EW_val = float("inf")
best_mae_EW_val = None
best_mape_EW_val = None
best_r2_EW_val = None
best_params_EW = None

resultsEW_val = dict(ytrue=[], yhat=[]) #entender melhor as estruturas de dicionario
scoringEW_val = dict(rmse=[], mae=[], mape=[], r2=[])

print("Expanding Window")

for i, (trainidxs, testidxs) in enumerate(expanding_window_test.split(df)):
    # Dados de treino
    context_df = df[trainidxs] 

    # Dados de validaçãok
    y_t = df[testidxs]
    context_future = y_t.drop("water_produced", axis=1)

    predictions = pipeline.predict_df(
        context_df,
        id_column="unique_id",
        future_df=context_future,
        timestamp_column="timestamp",
        quantile_levels=[0.1, 0.5, 0.9],
        prediction_length=len(y_t),
        target="water_produced"
)

    median = predictions["0.5"]
    ytrue = y_t["water_produced"]

    resultsEW_val["ytrue"].append(ytrue) #append adiciona os valores em blocos (tanto faz se é string, macaco, banana)
    resultsEW_val["yhat"].append(median)

    print(i)

ytrue_val_EW = []
yhat_val_EW = []

# Percorre os resultados e concatena os valores de cada array
for i in range(len(resultsEW_val["ytrue"])):
    ytrue_val_EW.extend(resultsEW_val["ytrue"][i]) #extend adiciona os valores individualmente iteravelmente
    yhat_val_EW.extend(resultsEW_val["yhat"][i])

# Converte as listas para arrays numpy
ytrue_val = np.array(ytrue_val_EW)
yhat_val = np.array(yhat_val_EW)

for i in range(len(resultsEW_val["ytrue"])):
    ytrue_last = resultsEW_val["ytrue"][i]
    yhat_last = resultsEW_val["yhat"][i]

    if len(ytrue_last) == 0: #?? teria como ytrue_last ser 0?
        continue

    rmse = np.sqrt(mean_squared_error(ytrue_last, yhat_last))
    mae = mean_absolute_error(ytrue_last, yhat_last)
    mape = mean_absolute_percentage_error(ytrue_last, yhat_last)
    r2 = r2_score(ytrue_last, yhat_last)
    
    scoringEW_val["rmse"].append(rmse)
    scoringEW_val["mae"].append(mae)
    scoringEW_val["mape"].append(mape)
    scoringEW_val["r2"].append(r2)

rmse_mean = round(np.mean(scoringEW_val["rmse"]), 2)
mae_mean = round(np.mean(scoringEW_val["mae"]), 2)
mape_mean = round((np.mean(scoringEW_val["mape"]) * 100), 2)
r2_mean = round(np.mean(scoringEW_val["r2"]), 2)

if rmse_mean < best_rmse_EW_val: #Nao tinha o porque dessa verificação aqui
    best_rmse_EW_val = rmse_mean
    best_mae_EW_val = mae_mean
    best_mape_EW_val = mape_mean
    best_r2_EW_val = r2_mean

print("Best_RMSE_EW_Val : ", best_rmse_EW_val)
print("Best_R2_EW_Val:", best_r2_EW_val)
print("Best_MAE_EW_Val:", best_mae_EW_val)
print("Best_MAPE_EW_Val:", best_mape_EW_val)

# Salva as melhores metricas
with open(metrics_file, "a") as f:
    f.write(f"CHRONOS-EW,{rmse_mean},{mae_mean},{mape_mean},{r2_mean},test\n")

# Escrever os valores reais e previstos em arquivo CSV
for i in range(len(resultsEW_val["ytrue"])):
    ytrue = resultsEW_val["ytrue"][i]
    yhat = resultsEW_val["yhat"][i]

    with open(values_file, "a") as f: #w destroi tudo e escreve ali, "a" pula uma linha e escreve
        for true, pred in zip(ytrue, yhat): #zip pega duas listas ou arrays e junta elas par a par, mas poderia usar muito bem a sintaxe padrao de indice i
            f.write(f"CHRONOS-EW,{true},{pred}\n")
