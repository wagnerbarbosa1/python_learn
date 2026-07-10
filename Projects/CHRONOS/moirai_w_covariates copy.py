import pandas as pd
from chronos import Chronos2Pipeline, ChronosPipeline
import numpy as np
import torch
import os
import datetime
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score
import matplotlib.pyplot as plt
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
from gluonts.dataset.common import ListDataset
import einops


class ExpandingWindow:
    def __init__(self, n_samples, trainw, step, horizon):
        self.n_samples = n_samples
        self.trainw = trainw
        self.step = step
        self.horizon = horizon

    def split(self):
        for k in range(self.trainw, self.n_samples - self.horizon + 1, self.step): #+1 só porque o range exclui o limite superior
            #           k é o conjunto de treinamento
            trainidxs = slice(0, k)
            testidxs = slice(k, k + self.horizon)

            yield trainidxs, testidxs

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/datasets/df_chronos2_10_covariates_no_repeat.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

expanding_window_test = ExpandingWindow(
    n_samples=len(df),
    trainw= 384, #o tamanho da janela inicial
    step=1, #passo
    horizon=2 #horizonte de previsao
)

features = ["is_holiday","precipitation_median","temperature_2m_previsao_mean",
            "shortwave_radiation_previsao_std", "volume_trend_7d",
            "day","dayofweek_sin","dayofweek_cos","season_sin","season_cos"]

# CORREÇÃO (já combinada antes): elimina o data leakage em volume_trend_7d,
# defasando a feature pelo horizonte de previsão, e preenche NaNs de forma
# causal (em vez de deixar o GluonTS preencher com 0 por padrão, que distorce
# colunas de escala real como temperatura).
df["volume_trend_7d"] = df["volume_trend_7d"].shift(expanding_window_test.horizon)
for col in features:
    df[col] = df[col].ffill().bfill()

# Teto de contexto (mesmo papel do "context_length" fixo do código de
# referência, ex: 1095 para EW). Ajuste esse valor se quiser um teto menor.
max_context = expanding_window_test.n_samples

model = Moirai2Forecast(
    module=Moirai2Module.from_pretrained(f"Salesforce/moirai-2.0-R-small"),
    prediction_length=expanding_window_test.horizon,
    context_length=max_context,
    target_dim=1,
    feat_dynamic_real_dim=len(features), #dimensoes das covariates
    past_feat_dynamic_real_dim=0 #dimensoes das covariates necessariamente passadas
    )

predictor = model.create_predictor(batch_size=32)

resultsEW_val = dict(ytrue0=[], ytrue1=[], yhat0=[], yhat1=[])
print("Start Expanding Window")

for i, (trainidxs, testidxs) in enumerate(expanding_window_test.split()):

    # LÓGICA EMPRESTADA DO CÓDIGO DE REFERÊNCIA:
    # em vez de um único df_window com o target do horizonte mascarado em NaN,
    # separamos context_df (o que o modelo já "viu") de future_df (o horizonte
    # a prever). O target do ListDataset é só o contexto (sem mascaramento),
    # e as covariates (feat_dynamic_real) entram já concatenadas
    # contexto+futuro — formato que o Moirai2 espera nativamente para
    # covariates conhecidas no futuro, sem precisar de nenhum truque de NaN.
    context_df = df.iloc[trainidxs]
    future_df = df.iloc[testidxs]

    feat_array = np.stack(
        [
            pd.concat([context_df[feat], future_df[feat]]).values.astype(np.float32)
            for feat in features
        ]
    )

    dataset = ListDataset(
        [{
            "start": context_df["timestamp"].iloc[0],
            "target": context_df["water_produced"].values.astype(np.float32),
            "feat_dynamic_real": feat_array,
        }],
        freq="D"
    )

    forecast = list(predictor.predict(dataset))[0]
    median = forecast.quantile(0.5)

    ytrue = future_df["water_produced"].values

    resultsEW_val["ytrue0"].append(ytrue[0])
    resultsEW_val["ytrue1"].append(ytrue[1])
    resultsEW_val["yhat0"].append(median[0])
    resultsEW_val["yhat1"].append(median[1])

    print(i)


df_result = pd.DataFrame(resultsEW_val)

# Datas de início de cada janela de teste, alinhadas por posição (evita o bug
# de NaT de antes, quando o pandas tentava alinhar por índice).
test_start_positions = list(range(
    expanding_window_test.trainw,
    expanding_window_test.n_samples - expanding_window_test.horizon + 1,
    expanding_window_test.step,
))
df_result["timestamp"] = df["timestamp"].iloc[test_start_positions].reset_index(drop=True)

rmse0 = round(np.sqrt(mean_squared_error(df_result["ytrue0"], df_result["yhat0"])), 3)
mae0 = round(mean_absolute_error(df_result["ytrue0"], df_result["yhat0"]), 3)
mape0 = round(mean_absolute_percentage_error(df_result["ytrue0"], df_result["yhat0"]), 3)
r20 = round(r2_score(df_result["ytrue0"], df_result["yhat0"]), 3)

rmse1 = round(np.sqrt(mean_squared_error(df_result["ytrue1"].dropna(), df_result["yhat1"].dropna())), 3)
mae1 = round(mean_absolute_error(df_result["ytrue1"].dropna(), df_result["yhat1"].dropna()), 3)
mape1 = round(mean_absolute_percentage_error(df_result["ytrue1"].dropna(), df_result["yhat1"].dropna()), 3)
r21 = round(r2_score(df_result["ytrue1"].dropna(), df_result["yhat1"].dropna()), 3)

print("RMSE : ", rmse0)
print("R2 : ", r20)
print("MAE : ", mae0)
print("MAPE : ", mape0)

print("\nRMSE : ", rmse1)
print("R2 : ", r21)
print("MAE : ", mae1)
print("MAPE : ", mape1)

fig, ax = plt.subplots(figsize=(12, 6))
plt.style.use('default')

ax.plot(df_result["timestamp"], df_result["ytrue0"], color='#d3d3d3', alpha = 0.8, linewidth=1.0, label='Water_produced')

ax.plot(df_result["timestamp"], df_result["yhat0"], color="#2554b9", linewidth=1.3, alpha=0.6, label='Chronos2')

plt.title('Chronos2 x Water_produced', 
          fontsize=16, loc='left', pad=20, color='#333333')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#cccccc')
ax.spines['bottom'].set_color('#cccccc')


ax.tick_params(axis='both', colors='#666666')


plt.legend(frameon=False, loc='upper left', fontsize=9)


plt.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()

output_graph = "moirai_graph"
if not os.path.exists(output_graph):
    os.makedirs(output_graph)


current_time = datetime.datetime.now()

timestamp = current_time.strftime("%Y-%m-%d-%H-%M-%S")

graphs_file = os.path.join(output_graph, f"graph_moirai_{timestamp}")

plt.savefig(graphs_file)

# diretórios
output_dir = "moirai_metrics_directory"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

metrics_file = os.path.join(output_dir, f"metrics_moirai_{timestamp}.csv")

with open(metrics_file, "w") as f: #with garante que eu abra e feche o arquivo
    f.write("model,rmse0,mae0,mape0,r20,rmse1,mae1,mape1,r21,split\n")

# Salva as metricas
with open(metrics_file, "a") as f:
    f.write(f"CHRONOS-EW,{rmse0},{mae0},{mape0},{r20},{rmse1},{mae1},{mape1},{r21},test\n")

# CSV com ytrue e yhat
output_dir2 = "moirai_forecast_yhat_ytrue"
if not os.path.exists(output_dir2):
    os.makedirs(output_dir2)

values_file = os.path.join(output_dir2, f"results_moirai_{timestamp}.csv")

df_result.to_csv(values_file, index=False)