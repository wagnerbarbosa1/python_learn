from Pessoa import BoaPessoa

macaco = BoaPessoa('macaco', 'heroi', 'bom', '20')
macaco.mudança_de_comportamento('Embriagada')
print(BoaPessoa.ano_atual)
print(macaco.ano_atual)

babuino = BoaPessoa('barou', 'vilao', 'mau', '50')

cervejudo = BoaPessoa.construtor_por_ano_nascimento('wagner', 'bebaço', 'bom de bola', int(2005))
print(cervejudo.idade, babuino.nome)
