import pandas as pd
import optuna
import numpy as np

from sklearn.metrics import mean_squared_error

from mlforecast import MLForecast
from mlforecast.auto import AutoMLForecast, AutoRandomForest, AutoRidge, AutoXGBoost, AutoLightGBM
from mlforecast.lag_transforms import RollingMean, RollingStd

def rmse_loss(result, train_df=None):
    y_true = result['y']
    y_pred = result.iloc[:, -1] #pega todas as linhas (:) da ultima coluna (-1), funciona sempre porque o optuna gera um dataframe para cada modelo

    return np.sqrt(mean_squared_error(y_true, y_pred))

def fit_config(trial): #o parametro trial é um objeto do optuna que carrega consigo métodos para sugerir hiperparâmetros
    return {
        "static_features": []
    }

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Mlforecast/dataset_no_lags_ml.csv")
df['ds'] = pd.to_datetime(df['ds'])

fcts = AutoMLForecast(
    {
        "Rf": AutoRandomForest() #No autoML precisa ser passado dicionario, visto que vai ser testado muitos modelos
    },
    freq="D",
    num_threads= -1,
    season_length = 7,
    fit_config=fit_config #fit_config recebe função por isso isso é necessario, mandei uma referencia de função, nao a aplicação dela
)   
"""id_col="unique_id", Isso pode ser implementado em .fit para nao precisar trocar os nomes do dataframe
    time_col="ds",
    target_col="y","""

fcts.fit( #retorna o melhor modelo segundo o loss definido (por padrao é SMAPE)
    df = df,
    n_windows = 200,
    step_size = 2,
    h = 2,
    num_samples = 1, #numero de modelos com diferentes hiperparametros que serao testados
    loss = rmse_loss #passo somente a referência da função
)
model_selected = fcts.models_['Rf']

best_model_print = fcts.results_['Rf'].best_trial.user_attrs['config']

print(best_model_print['model_params'])
print(best_model_print.keys())
#Na escolha do modelo do random forest, esta acontecendo de 'criterion' : 'absolute_error' mesmo com loss = rmse_loss, resolver

result = model_selected.cross_validation(
    df = df,
    n_windows = 200,
    h = 2,
    static_features = [],
    step_size = 1
)

result.to_csv("Resultado_improvisado.csv")