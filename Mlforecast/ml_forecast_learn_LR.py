import pandas as pd
from utilsforecast.plotting import plot_series

from mlforecast import MLForecast
from mlforecast.target_transforms import Differences
from sklearn.linear_model import LinearRegression
from mlforecast.lag_transforms import RollingMean, RollingStd

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Mlforecast/dataset_no_lags_ml.csv")
print(df.head())

df['ds'] = pd.to_datetime(df['ds'])

print(df['unique_id'].value_counts())

fcst = MLForecast(
    models=LinearRegression(),
    freq="D",
    #lags=[1, 7], #Lag de 1 dia 7 dias
    #target_transforms=[Differences([1,7])],    #Modificação direta na variável de previsão, ele subtrai conforme o dia colocado.
    lag_transforms={ #Faz outras transformações utilizando lags como referência
        1:[RollingStd(window_size=7), RollingMean(window_size=7)], #1 (lag que foi colocado) RollingSTD -> calcula o desvio padrao dos ultimos 7 dias
        7:[RollingStd(window_size=7), RollingMean(window_size=7)]
    }
)
#prep = fcst.preprocess(df, static_features=[]) #fcst.preprocess modifica o dataset para uma forma de dataset que a biblioteca trabalha
#Serve para identificar as features e inspecionar o dataframe

#prep.drop(columns=['unique_id', 'ds']).corr()['y'] #Calcula a matriz de correlação de person com drop nas colunas que nao sao numericas

#print(prep.columns)

#prep.to_csv("Mlforecast/dataset_preprocess.csv")

#preds = fcst.predict(1) #Erro colunas not in index, esse comando preve o proximo valor depois do ultimo valor do dataframe
#como no dataframe o proximo valor nao temos as exogenous features, ele da erro

#last_vals = df.groupby('unique_id').tail(1) #groupby divide os dados em grupos, aplica uma função em cada grupo e junta o resultado
#print(last_vals)

result = fcst.cross_validation( 
    df=df,
    static_features=[],
    h = 2, #tamanho da janela
    n_windows= 100, #quantos backstests serão feitos #n_windows = max(0, (N - initial_window - h) // step_size + 1) FORMULA N_WINDOWS
    refit = True #define se o modelo é treinado novamente
)

result.to_csv("resultado_sem_lags.csv")