import pandas as pd

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Projects/joined_dataset.csv")
df['unique_id'] = 'series_1'
df.to_csv('Projects/teste_dataset.csv', index=0)