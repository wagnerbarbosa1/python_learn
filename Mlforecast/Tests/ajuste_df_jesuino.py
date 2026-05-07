import pandas as pd

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Mlforecast/Tests/dataset_jesuino_w_id.csv", parse_dates=[0])
df = df.set_index("timestamp").asfreq("D") #cria frequencia diaria e insere as datas faltantes

num_cols = df.select_dtypes(include=["number"]).columns
cat_cols = df.select_dtypes(exclude=["number"]).columns

df[num_cols] = df[num_cols].interpolate(method="linear")
df[num_cols] = df[num_cols].round(2)

df = df.reset_index()

df.to_csv("dataset_corrigido.csv", index=False)
