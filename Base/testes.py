import pandas as pd

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Projects/MOIRAI/standardized_dataset.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df.set_index("timestamp", inplace=True) #inplace true modifica o dataset original, inplace false cria uma cópia do dataset
df.to_csv("teste.csv")