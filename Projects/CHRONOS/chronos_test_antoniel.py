import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
    mean_absolute_error,
)
from sklearn.model_selection import train_test_split
import math
import os
import itertools
import datetime
import torch

from chronos import ChronosPipeline
from chronos import Chronos2Pipeline

class SlidingWindow:
    #   Vai instânciar a classe e vai necessitar da definição do tamanho das amostras
    def __init__(self, n_samples, trainw, testw):
        self.n_samples = n_samples #numero de amostras
        self.trainw = trainw
        self.testw = testw

        self.n_splits = math.ceil((self.n_samples - self.trainw) / testw)

        #       Faz uma verificação e aponta um erro caso as condições não sejam atendidas
        assert n_samples != self.trainw #verifica se o numero de amostras é diferente do numero de treino se sim tranquilo se nao da erro
        assert self.testw > 0

    #   Realiza as divisões para os conjuntos
    def split(self, X, y=None, groups=None):
        #       Gera duas sequências de dados, indo de treino ao final, com o passo de teste
        for i, k in enumerate(range(self.trainw, self.n_samples, self.testw)): #range gera uma sequencia de numeros range(começo, final, passo)
            #ex range(1,5) -> 1, 2, 3, 4 lembre-se que no python o stop não é incluso mas o start é;

            #           Faz a separação dos dados
            trainidxs = slice(k - self.trainw, k) #slice(start, stop, step) regra para cortar a função, basicamente cria um espaço ali de regra pra cortar a função
            testidxs = slice(k, k + self.testw)

            # verificação da última iteração
            if i + 1 == self.n_splits:
                testidxs = slice(k, self.n_samples)

            yield trainidxs, testidxs #yield transforma a função em uma função geradora, é uma espécie de return buffado

            if i + 1 == self.n_splits:
                break

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits
    
#   Classe similimar a Sliding Window, mudando somente a divisão dos dados
class ExpandingWindow:
    def __init__(self, n_samples, trainw, testw):
        self.n_samples = n_samples
        self.trainw = trainw
        self.testw = testw

        self.n_splits = math.ceil((self.n_samples - self.trainw) / testw)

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
    
df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Projects/MOIRAI/standardized_dataset.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df.set_index("timestamp", inplace=True) #inplace true modifica o dataset original, inplace false cria uma cópia do dataset

target = df.iloc[:, 0] #variavel de previsao, todas as linha primeira coluna
features = df.iloc[:, 1:] #exogenous features todas as linhas da segunda coluna adiante

scaler = MinMaxScaler()
features_normalized = scaler.fit_transform(features)
target_normalized = scaler.fit_transform(target.values.reshape(-1, 1))  #transforma todos os dados em uma coluna (-1 significa todos) reshape(linha, coluna)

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

output_dir3 = "output_chronos_samples"
if not os.path.exists(output_dir3):
    os.makedirs(output_dir3)

others_file = os.path.join(output_dir3, f"chronos_samples{timestamp}.csv")

with open(others_file, "w") as f:
    f.write("model,preds,iteration\n")

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cuda",
    torch_dtype=torch.bfloat16 #é um tipo bom para IA porque representa grandes escalas sem usar tanta memoria quanto float32
)

expanding_window_test = ExpandingWindow(
    n_samples=len(df),
    trainw= 560, #o tamanho da janela inicial
    testw=2, #teste e passo
)

best_rmse_EW_val = float("inf") #seta um numero infinito kkkkkkkkkk
best_mae_EW_val = None
best_mape_EW_val = None
best_r2_EW_val = None
best_params_EW = None

resultsEW_val = dict(ytrue=[], yhat=[]) #entender melhor as estruturas de dicionario
scoringEW_val = dict(rmse=[], mae=[], mape=[], r2=[])

print("Expanding Window")
# Loop para Expanding Window
for i, (trainidxs, testidxs) in enumerate(expanding_window_test.split(df)):
    # Dados de treino
    X = features_normalized[trainidxs]
    y = target_normalized[trainidxs] #faz um slice usando cada dia

    # Dados de validaçãok
    X_t = features_normalized[testidxs]
    y_t = target_normalized[testidxs]

    column = y.ravel() #transforma os dados de water_produced em um array
    df2 = pd.DataFrame({"water_produced": column}) #cria um dataframe só de water_produced com a coluna sendo as features 

    context_tensor = torch.tensor(df2["water_produced"].values, dtype=torch.float32) #transforma os valores de water_produced em tensores com tipos float32
    #qual o sentido de usar bfloat16 no chronos e float32 aqui?
    context_tensor = context_tensor.reshape(1, 1, -1) #transforma em um tensor de uma linha, e uma coluna

    predictions = pipeline.predict(
        context_tensor,
        prediction_length=len(y_t)
)

    preds_array = np.array(predictions[0]) #pega os valores das predições que estão em um tensor e transforma em um np.array

    low, median, high = np.quantile(preds_array[0], [0.1, 0.5, 0.9], axis=0) #calcula os 3 quartis padrao com 10%, 50% e 90% -- mas n faz nada com eles a não ser o median

    others = scaler.inverse_transform(preds_array[0].reshape(-1, 1))
    yhat = scaler.inverse_transform(median.reshape(-1, 1)) #o yhat é a mediana dos 20 samples de previsao do chronos
    ytrue = scaler.inverse_transform(y_t)

    resultsEW_val["ytrue"].append(ytrue) #append adiciona os valores em blocos (tanto faz se é string, macaco, banana)
    resultsEW_val["yhat"].append(yhat)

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

# print("Best_Params_EW_Val", best_params_EW)
print("Best_RMSE_EW_Val : ", best_rmse_EW_val)
print("Best_R2_EW_Val:", best_r2_EW_val)
print("Best_MAE_EW_Val:", best_mae_EW_val)
print("Best_MAPE_EW_Val:", best_mape_EW_val)