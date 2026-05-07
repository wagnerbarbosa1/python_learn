import random 

def numeros_pares(x):
    for i in range(x):
        k = random.randint(0, 1000000)
        if k % 2 == 0:
            yield k #yield faz a função se transformar em uma função geradora

for k in numeros_pares(10):
    print(k)