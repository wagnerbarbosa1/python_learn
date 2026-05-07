import pandas as pd
import optuna
import numpy as np

from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from mlforecast import MLForecast
from mlforecast.auto import AutoMLForecast, AutoRandomForest, AutoRidge, AutoXGBoost, AutoLightGBM
from mlforecast.lag_transforms import RollingMean, RollingStd

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Mlforecast/dataset_no_lags_ml.csv")
df['ds'] = pd.to_datetime(df['ds'])

x_train, x_test = train_test_split(
    df,
    test_size=0.25,
    shuffle=False
)

def fit_config(trial): #o parametro trial é um objeto do optuna que carrega consigo métodos para sugerir hiperparâmetros
    return {
        "static_features": []
    }

def rmse_loss(result, train_df=None):
    y_true = result['y']
    y_pred = result.iloc[:, -1] #pega todas as linhas (:) da ultima coluna (-1), funciona sempre porque o optuna gera um dataframe para cada modelo

    return np.sqrt(mean_squared_error(y_true, y_pred))

models = AutoMLForecast(
    {
        "Rf": AutoRandomForest(), #No autoML precisa ser passado dicionario, visto que vai ser testado muitos modelos
        'Ridge' : AutoRidge(),
        'XGB' : AutoXGBoost(),
        "ALGBM" : AutoLightGBM()
    },
    freq="D",
    num_threads= -1,
    season_length = 7,
    fit_config=fit_config #fit_config recebe função por isso isso é necessario, mandei uma referencia de função, nao a aplicação dela
)

models.fit( #retorna o melhor modelo segundo o loss definido (por padrao é SMAPE), EM FORMATO DE DICIONARIO QUE JÁ É UM MLFORECAST
    df = x_train,
    n_windows = 200, #400 dias de model_selection
    step_size = 2,
    h = 2,
    num_samples = 600, #numero de modelos com diferentes hiperparametros que serao testados
    loss = rmse_loss #passo somente a referência da função
)

best_models = {}
best_params = {}

for name_model in models.models_.keys():
    model = models.models_[name_model]
    param = models.results_[name_model].best_trial.user_attrs['config']

    best_models[name_model] = model
    best_params[name_model] = param

    print(f"----- Modelo: {name_model} -----")
    print(f"----- Best_params: ----- {param}")


result_cv_per_model = {}
df_cv_unificado = None

for name_model, best_mlf_pipeline in models.models_.items():
    print(f"Avaliando: {name_model}")
    
    cv_result = best_mlf_pipeline.cross_validation(
        df=df,
        static_features=[],
        h=2, 
        n_windows=80,
        step_size=2,
        refit=True
    )

    if df_cv_unificado is None:
        df_cv_unificado = cv_result
    else:
        df_cv_unificado = pd.merge(
            df_cv_unificado, 
            cv_result, 
            on=['unique_id', 'ds', 'y', 'cutoff'], 
            how='left'
        )

df_cv_unificado.to_csv("output_4_models_600_samples.csv")




