import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("/home/wagner-barbosa/Python_Learn/Mlforecast/Graphs/dataset_w_timestamp_chronos_10_covariates.csv")
#df['ds'] = pd.to_datetime(df['ds'])

#df = pd.read_csv("/home/wagner-barbosa/Python_Learn/output_chronos_formated/df_chronos2__27_03_2026.csv")
df['timestamp'] = pd.to_datetime(df['timestamp'])

fig, ax = plt.subplots(figsize=(12, 6))
plt.style.use('default')

ax.plot(df["timestamp"], df['ytrue0'], color='#d3d3d3', alpha = 0.8, linewidth=1.0, label='Water_produced')

#-- PLOTS CHRONOS --
ax.plot(df["timestamp"], df["yhat0"], color="#2554b9", linewidth=1.3, alpha=0.6, label='Chronos2\nR20: 0.768 RMSE0: 7077.04\nMAE0: 5418.733 MAPE0: 0.025')

#-- PLOTS BASE MODELS --
#ax.plot(df["ds"], df["Rf"], color="#b92525", linewidth=1.3, alpha=0.6, label='Random Forest RMSE: 9042.34')
#ax.plot(df["ds"], df["Ridge"], color="#0077ff", linewidth=1.3, alpha=0.8, label='Ridge RMSE: 9657.19')
#ax.plot(df["ds"], df["XGB"], color="#249b24", linewidth=1.3, label='XGBoost RMSE: 8591.61')
#ax.plot(df["ds"], df["ALGBM"], color="#e622d6", linewidth=1.3, label='LightGBM RMSE: 8477.89')

plt.title('Chronos2 x Water_produced', 
          fontsize=16, loc='left', pad=20, color='#333333')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#cccccc')
ax.spines['bottom'].set_color('#cccccc')


ax.tick_params(axis='both', colors='#666666')

# 4. Legenda sem borda e bem posicionada
plt.legend(frameon=False, loc='upper left', fontsize=9)

# 5. Adicionar uma grade muito suave apenas no eixo Y para referência
plt.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig("/home/wagner-barbosa/Python_Learn/Mlforecast/Graphs/Chronos_2_w_10_covariate")
plt.show()