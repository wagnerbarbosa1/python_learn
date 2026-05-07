from datetime import datetime

class BoaPessoa:

    ano_atual = int(datetime.strftime(datetime.now(), '%Y')) #Variável global da classe, ela está em todas as instâncias
    #Para alterar variaveis de classe se usaria BoaPessoa.ano_atual e nao as instancias criadas, se tentar, sera criado uma nova variavel e nao modificado a variavel de classe

    def __init__(self, nome, caracteristica, temperamento, idade): #Quando cria uma instancia é necessario que elas tenham caracteristicas determinadas depois do self
        self.caracteristica = caracteristica
        self.temperamento = temperamento
        self.idade = idade
        self.nome = nome
    
    def mudança_de_comportamento(self, temperamento):
        if self.temperamento == temperamento:
            print("Não há como mudar um temperamento já infundido")
            return
        self.temperamento = temperamento
        print(f'A pessoa está {self.temperamento}')

    @classmethod #Usado para criar construtores alternativos -> referencio a classe por inteiro (variaveis globais), e não a instãncia
    def construtor_por_ano_nascimento(cls, nome, caracteristica, temperamento, ano):
        idade = cls.ano_atual - ano
        return cls(nome, caracteristica, temperamento, idade)

    def ação(self): #O self funciona para chamar o objeto criado. (referencia a propria instancia)
        print('Pessoa chuta uma bola')

    @staticmethod #Metodo que nao depende da classe e nem da instancia, padraozao que por conveniencia ta dentro do codigo
    def palavra_aleatoria():
        return 'banana'
    
    #getter camada de abstração, quando pede o valor de nome ele chama essa função
    @property
    def nome(self):
        return self._nome 

    #setter camada de abstração para filtrar possiveis problemas do programa, o que era para ser int ta como str etc
    @nome.setter
    def nome(self, palavra):
        self._nome = palavra.upper()
    
