import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression

# 1. Carregar a Base de Dados Completa
print("1. Carregando dados...")
# Usando o nome padrão discutido anteriormente 
df = pd.read_csv('/home/wagner-barbosa/Python_Learn/datasets/database_completa.csv') 

# Garantir que está ordenado por tempo (crucial para lags)
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.sort_values('datetime').reset_index(drop=True)

# Remover as colunas de soma (redundantes com as médias)
cols_to_drop = [col for col in df.columns if col.endswith('_sum')]
df = df.drop(columns=cols_to_drop)

# 2. Engenharia de Lags e Tendência (Auto-regressão)
print("2. Criando features de Lags e Tendência...")
df['volume_lag_1'] = df['volume'].shift(1)
df['volume_lag_7'] = df['volume'].shift(7)
df['volume_trend_7d'] = df['volume_lag_1'].rolling(window=7).mean()

# 3. Engenharia de Tempo e Encoding Cíclico
print("3. Executando codificação temporal cíclica...")
df['year'] = df['datetime'].dt.year
df['month'] = df['datetime'].dt.month
df['day'] = df['datetime'].dt.day
df['dayofyear'] = df['datetime'].dt.dayofyear

feature_blocks = {}

def add_cyclical_block(df, col_name, max_val, blocks_dict):
    if col_name in df.columns:
        df[f'{col_name}_sin'] = np.sin(2 * np.pi * df[col_name] / max_val)
        df[f'{col_name}_cos'] = np.cos(2 * np.pi * df[col_name] / max_val)
        blocks_dict[col_name] = [f'{col_name}_sin', f'{col_name}_cos']
    return df

df = add_cyclical_block(df, 'month', 12, feature_blocks)
df = add_cyclical_block(df, 'dayofyear', 365.25, feature_blocks)
df = add_cyclical_block(df, 'dayofweek', 7, feature_blocks)
df = add_cyclical_block(df, 'season', 4, feature_blocks)

# Remover colunas temporais brutas originais
df = df.drop(columns=['datetime', 'month', 'dayofyear', 'dayofweek', 'season'])

# 4. Preparação e Limpeza para IA
print("4. Limpando dados residuais...")
df_train = df.dropna(subset=['volume', 'volume_lag_1', 'volume_lag_7', 'volume_trend_7d']).copy()

# Converter booleanos para 0 e 1 numérico
bool_cols = ['is_weekend', 'is_holiday', 'is_carnival', 'is_school_recess']
for col in bool_cols:
    if col in df_train.columns:
        df_train[col] = df_train[col].astype(int)

# Agrupar o restante das features numéricas "normais" em blocos unitários
for col in df_train.columns:
    if col != 'volume' and not any(col in cols for cols in feature_blocks.values()):
        feature_blocks[col] = [col]

# Separar Target e Features
X = df_train.drop(columns=['volume'])
y = df_train['volume']

# 5. Análise Grouped mRMR (Processamento Silencioso)
print("5. Calculando ranking otimizado pelo mRMR (Isso pode levar alguns segundos)...")
mi_scores = mutual_info_regression(X, y, random_state=42)
mi_series = pd.Series(mi_scores, index=X.columns)
corr_matrix = X.corr().abs()

# Relevância média dos blocos
block_relevance = {}
for block, cols in feature_blocks.items():
    valid_cols = [c for c in cols if c in X.columns]
    if valid_cols:
        block_relevance[block] = mi_series[valid_cols].mean()

k = len(block_relevance)
selected_blocks = []
unselected_blocks = list(block_relevance.keys())

# O 1º bloco selecionado é sempre o de maior informação puramente falando
first_block = max(block_relevance, key=block_relevance.get)
selected_blocks.append(first_block)
unselected_blocks.remove(first_block)

# Iterar avaliando Mínima Redundância e Máxima Relevância simultaneamente
for _ in range(k - 1):
    if not unselected_blocks: break
    mrmr_scores = {}
    
    selected_cols = []
    for b in selected_blocks:
        selected_cols.extend(feature_blocks[b])
        
    for block in unselected_blocks:
        relevance = block_relevance[block]
        block_cols = feature_blocks[block]
        redundancy = corr_matrix.loc[block_cols, selected_cols].mean().mean()
        
        mrmr_scores[block] = relevance - redundancy
        
    best_block = max(mrmr_scores, key=mrmr_scores.get)
    selected_blocks.append(best_block)
    unselected_blocks.remove(best_block)

# 6. Exibição Simples e Exportação
print("\n" + "="*50)
print("--- RANKING FINAL DE IMPORTÂNCIA DAS FEATURES ---")
print("="*50)

results = []
for i, block in enumerate(selected_blocks, 1):
    print(f"{i:02d}. {block}")
    results.append({'Ranking': i, 'Feature': block})

print("="*50)

df.to_csv("dataset_all_features_engineering.csv", index=False)