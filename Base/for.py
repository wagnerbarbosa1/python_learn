#a funcao range aceita tres argumentos range(inicio, final, passo) o final ele nao é associado i.e. é sempre um menor do que ele, já o 1 ele é associado.
#Se o inicial nao for divisivel pelo final entao ele ira rodar sobrando e nao parando, ex range(1, 11, 4) tera 3 iterações

for item in range(1, 11, 4):
    print(item)


times = ['santos', 'sao paulo', 'gremio', 'corinthias']
for i, j in enumerate(times): #enumerate retorna a posição da variavel e o conteudo dela
    print(f'{i} time: {j}')

#Diferença da tupla para a lista é que a tupla é imutável, ela funciona como uma string, em laços de repetição ela itera mais rapido; tupla () ; lista ()

if __name__ == '__main__': #__name__ é uma variavel que tem como valor o nome do modulo, quando __name__ == '__main__' sgnifica que o modulo esta sendo executado em seu proprio arquivo
    pass

#Dicionário

bom_discurso = {
    'logos' : 'logica',
    'pathos' : 'conexao',
    'ethos' : 'sentimento',
    'qualidade do discurso' : 0.75,
    'key' : 'value' #as chaves sao imutaveis, nao se pode usar estruturas como listas para definir uma chave
}

print(f'a parte que da estrutura para um discurso: {bom_discurso["logos"]} ') #o print nao diferencia ' de uma f string e da mensagem principal, necessario transitar de ' para "

bom_discurso['retorica'] = 'a arte de falar'
print(bom_discurso)

del bom_discurso['key']
print(bom_discurso)
print(bom_discurso.items())

for i,j in bom_discurso.items(): #Desse jeito utiliza o i como key e j como value
    print(f'{i} : {j}')