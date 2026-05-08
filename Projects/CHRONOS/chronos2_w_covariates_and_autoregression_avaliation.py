import pandas as pd
from chronos import Chronos2Pipeline
import numpy as np
import torch
import os
import datetime
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score

class ExpandingWindow:
    def __init__(self, n_samples, trainw, testw, step, pred):
        self.n_samples = n_samples #numero de dados do csv
        self.trainw = trainw #janela de treino
        self.testw = testw #janela de teste
        self.step = step #passos
        self.pred = pred #janela de previsao
        self.n_folds = int(np.ceil((self.n_samples - self.trainw) / self.testw))

        assert n_samples != self.trainw
        assert self.testw > 0       

    def fold(self):
        for i, janela in enumerate(range(self.trainw, self.n_samples, self.testw)):
            trainidxs = slice(0, janela)
            testidxs = slice(janela, janela + self.testw)

            if i + 1 == self.n_folds:
                testidxs = slice(janela, self.n_samples)

            yield trainidxs, testidxs

            if i + 1 == self.n_folds:
                break

    def get_n_folds(self):
        return self.n_folds

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Projects/CHRONOS/dataset_no_lags_chronos_id.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

current_time = datetime.datetime.now()
timestamp = current_time.strftime("%Y-%m-%d-%H-%M")

output_dir = "output_oficial"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

metrics_file = os.path.join(output_dir, f"metrics-chronos_{timestamp}.csv")
with open(metrics_file, "w") as f:
    f.write("model,rmse,mae,mape,r2,split\n")

output_dir2 = "output_ytrue_yhat_oficial"
if not os.path.exists(output_dir2):
    os.makedirs(output_dir2)

values_file = os.path.join(output_dir2, f"results_chronos-{timestamp}.csv")
with open(values_file, "w") as f:
    f.write("model,ytrue,yhat\n")

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cuda",
    torch_dtype=torch.bfloat16 # Ótima escolha para balancear precisão e memória
)

expanding_window_test = ExpandingWindow(
    n_samples=len(df),
    trainw=405, 
    testw=30, 
    pred=2, 
    step=1 
)

print("Start Expanding window")

ytrue_all = []
yhat_all = []
yhat_context_damage_all = []

for fold_idx, (trainidxs, testidxs) in enumerate(expanding_window_test.fold()):
    print(f"\nProcessing Fold {fold_idx + 1}/{expanding_window_test.get_n_folds()}")
    
    base_train_df = df.iloc[trainidxs].copy()
    test_df = df.iloc[testidxs].copy()

    pred_window = expanding_window_test.pred
    step_size = expanding_window_test.step

    for i,j in enumerate(range(0, len(test_df) - pred_window + 1, step_size)):
        
        current_context = pd.concat([base_train_df, test_df.iloc[:j]]).copy()

        ytrue = test_df.iloc[i]["water_produced"]
        ytrue_all.append(ytrue)

        for k in range(pred_window):
            future_idx = j + k
            
            future_row = test_df.iloc[[future_idx]].drop("water_produced", axis=1)

            predictions = pipeline.predict_df(
                current_context,
                id_column="unique_id",
                future_df=future_row,
                timestamp_column="timestamp",
                quantile_levels=[0.1, 0.5, 0.9],
                prediction_length=1,
                target="water_produced"
            )

            yhat = predictions["0.5"].iloc[0]
            
            if k == 0:
                yhat_all.append(yhat)
            if k == 1:
                yhat_context_damage_all.append(yhat)

            new_row = test_df.iloc[[future_idx]].copy()
            new_row["water_produced"] = yhat
            current_context = pd.concat([current_context, new_row], ignore_index=True)


print("\nCalculando métricas finais...")


ytrue_val = np.array(ytrue_all)
yhat_val = np.array(yhat_all)
yhat_val2 = np.array(yhat_context_damage_all)


rmse1 = round(np.sqrt(mean_squared_error(ytrue_val, yhat_val)), 2)
mae1 = round(mean_absolute_error(ytrue_val, yhat_val), 2)
mape1 = round((mean_absolute_percentage_error(ytrue_val, yhat_val) * 100), 2)
r2_1 = round(r2_score(ytrue_val, yhat_val), 2)

rmse2 = round(np.sqrt(mean_squared_error(ytrue_val, yhat_val2)), 2)
mae2 = round(mean_absolute_error(ytrue_val, yhat_val2), 2)
mape2 = round((mean_absolute_percentage_error(ytrue_val, yhat_val2) * 100), 2)
r2_2 = round(r2_score(ytrue_val, yhat_val2), 2)

print(f"RMSE_1: {rmse1}")
print(f"MAE_1: {mae1}")
print(f"MAPE_1: {mape1}%")
print(f"R2_1: {r2_1}")

print(f"RMSE_1: {rmse2}")
print(f"MAE_1: {mae2}")
print(f"MAPE_1: {mape2}%")
print(f"R2_1: {r2_2}")


with open(metrics_file, "a") as f:
    f.write(f"CHRONOS-EW-1,{rmse1},{mae1},{mape1},{r2_1},test\n")
    f.write(f"CHRONOS-EW-2,{rmse2},{mae2},{mape2},{r2_2},test\n")

with open(values_file, "a") as f:
    for true_val, pred_val,pred2_val in zip(ytrue_val, yhat_val, yhat_val2):
        f.write(f"CHRONOS-EW,{true_val},{pred_val},{pred2_val}\n")
