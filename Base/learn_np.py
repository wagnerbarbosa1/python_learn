import numpy as np

a = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) #posso colocar o parametro dtype, dai eu faço dtype = float32 para tsfm's por exemplo
quantile = np.quantile(a, [0.9]) #pontos que dividem um conjunto de dados ordenado em intervalos iguais, i.e. se o argumento for 0.9 ele vai separar em 90% dos dados e 10%
#dos dados  -> Os quartis sao os quantis de 25, 50 e 75

print(quantile)