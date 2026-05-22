import torch

tensor0d = torch.tensor(1) #escalar ou tensor0d
tensor1d = torch.tensor([1, 2, 3]) #Vetor ou tensor1d
tensor2d = torch.tensor([[1, 2], [3, 4]]) #Matriz ou tensor2d
tensor3d = torch.tensor([[[1, 2, 5], [3, 4, 5]], [[5, 6, 6], [7, 8, 9]]]) #tensor com a matriz [1 , 2] e atrás [5 , 6]
                                                              #                    [3 , 4]         [7 , 8]

print(tensor1d.dtype) #por padrao o python atribui um int64 p/ um tensor (64 bits)

floatvector = torch.tensor([1.58684, 2.333, 6.8985])
print(floatvector.dtype) #por padrao quando atribuido um float ele atribui um float32 (32 bits)

tensor1dfloat = tensor1d.to(torch.float32) #posso mudar o tipo do meu tensor, atribuir mais bits para maior precisao
print(tensor1dfloat.dtype)

#------------ Operações de tensores ------------------
print(tensor3d.shape) #Mostra a dimensao do comprimento do tensor, da linha e da coluna respectivamente

print(tensor3d.reshape(3,1,4)) #Faz o reshape do tensor conforme especificado, a multiplicação das dimensoes deve ser o mesmo da multiplicação da dimensão anterior.
#em vez de usar reshape geralmente usam o view, funciona exatamente da mesma forma

matriz = torch.tensor([[10, 20], [30, 40], [50, 60], [70, 80]])

print(matriz @ tensor2d) #faz a multiplicação de tensores, aqui eu usei matrizes pq n faço ideia o que seria se fosse tensor

print(tensor2d.T) #.T faz a transposta do tensor, relembrando, transposta é mudar as linhas para colunas e colunas para linhas




