"""Classificação de pessoas em categorias com PyTorch.

Vetor de cada pessoa: [idade normalizada | cor (one-hot) | cidade (one-hot) | letras do nome]

Instalação:  pip install torch
Execução:    python classificacao_pessoas.py
"""
# ======================================================================
# IMPORTAÇÕES
# ======================================================================
# string e unicodedata: usados para transformar o nome em números.
# torch: cria os tensores (matrizes numéricas) e faz o treino.
# torch.nn: camadas e funções prontas de redes neurais.
import string
import unicodedata

import torch
from torch import nn

# ======================================================================
# CONFIGURAÇÕES
# ======================================================================
# A semente fixa o sorteio dos pesos iniciais, para o resultado se repetir
# entre execuções na mesma máquina.
torch.manual_seed(80)


# ======================================================================
# DADOS DE TREINO
# ======================================================================
# Cada dicionário é uma pessoa. nome, idade, cor e cidade são as entradas;
# categoria é a resposta certa que a rede deve aprender a prever.
pessoas = [
    {"nome": "Erick",    "idade": 30, "cor": "azul",     "cidade": "São Paulo", "categoria": "premium"},
    {"nome": "Ana",      "idade": 25, "cor": "vermelho", "cidade": "Rio",       "categoria": "medium"},
    {"nome": "Carlos",   "idade": 40, "cor": "verde",    "cidade": "Curitiba",  "categoria": "basic"},
    {"nome": "Mariana",  "idade": 33, "cor": "azul",     "cidade": "São Paulo", "categoria": "premium"},
    {"nome": "João",     "idade": 22, "cor": "vermelho", "cidade": "Rio",       "categoria": "medium"},
    {"nome": "Fernanda", "idade": 48, "cor": "verde",    "cidade": "Curitiba",  "categoria": "basic"},
    {"nome": "Lucas",    "idade": 29, "cor": "azul",     "cidade": "Campinas",  "categoria": "premium"},
    {"nome": "Beatriz",  "idade": 27, "cor": "vermelho", "cidade": "Campinas",  "categoria": "medium"},
    {"nome": "Roberto",  "idade": 55, "cor": "verde",    "cidade": "Rio",       "categoria": "basic"},
]

# ======================================================================
# VOCABULÁRIOS E LIMITES DA IDADE
# ======================================================================
# A rede só entende números. Aqui listamos os valores possíveis de cada campo
# de texto. A ordenação mantém cada valor sempre na mesma posição do vetor.
CORES = sorted({p["cor"] for p in pessoas})
CIDADES = sorted({p["cidade"] for p in pessoas})
CATEGORIAS = sorted({p["categoria"] for p in pessoas})

# Mínimo e máximo vêm SOMENTE do treino e são reaproveitados na previsão
IDADE_MIN = min(p["idade"] for p in pessoas)
IDADE_MAX = max(p["idade"] for p in pessoas)


# ======================================================================
# CODIFICAÇÃO: DE PESSOA PARA VETOR
# ======================================================================
# Normalização: deixa a idade entre 0 e 1, na mesma escala dos outros campos,
# para que um número grande como 55 não domine o treino.
#
# One-hot: uma posição por opção, com 1 na escolhida e 0 nas demais.
# Ex.: cores [azul, verde, vermelho] e 'verde' vira [0, 1, 0].
# Isso evita sugerir que uma cor é 'maior' que outra.
def normalizar_idade(idade):
    """Min-max: menor idade do treino vira 0, maior vira 1."""
    return (idade - IDADE_MIN) / ((IDADE_MAX - IDADE_MIN) or 1)


def one_hot(valor, vocabulario):
    """Valor desconhecido (ex.: cidade nova) vira um vetor só de zeros."""
    return [1.0 if valor == item else 0.0 for item in vocabulario]


def codificar_nome(nome):
    """Frequência de cada letra (a-z), sem acentos. Funciona com nomes novos."""
    limpo = unicodedata.normalize("NFD", nome.lower())
    letras = [c for c in limpo if c in string.ascii_lowercase]
    total = len(letras) or 1
    return [letras.count(l) / total for l in string.ascii_lowercase]


def vetorizar(p):
    vetor = [normalizar_idade(p["idade"])]
    vetor += one_hot(p["cor"], CORES)
    vetor += one_hot(p["cidade"], CIDADES)
    return vetor


# ======================================================================
# TENSORES DE TREINO
# ======================================================================
# X: uma linha por pessoa e uma coluna por característica.
# y: o índice da categoria correta de cada pessoa.
X = torch.tensor([vetorizar(p) for p in pessoas], dtype=torch.float32)
y = torch.tensor([CATEGORIAS.index(p["categoria"]) for p in pessoas])

# ======================================================================
# MODELO
# ======================================================================
# Linear(entradas, 16): combina as características em 16 neurônios.
# ReLU: zera valores negativos e permite aprender relações não lineares.
# Linear(16, categorias): gera uma pontuação para cada categoria.
#
# CrossEntropyLoss mede o erro. Adam ajusta os pesos; lr é o tamanho do passo
# e weight_decay freia pesos muito grandes.
modelo = nn.Sequential(
    nn.Linear(X.shape[1], 16),
    nn.ReLU(),
    nn.Linear(16, len(CATEGORIAS)),  # sem softmax: a CrossEntropyLoss já aplica
)

criterio = nn.CrossEntropyLoss()
otimizador = torch.optim.Adam(modelo.parameters(), lr=0.01, weight_decay=1e-3)

# ======================================================================
# TREINO
# ======================================================================
# Cada época passa por todos os exemplos e repete cinco passos:
# 1) zera os gradientes  2) calcula a saída  3) mede o erro
# 4) calcula os gradientes (backward)  5) atualiza os pesos (step)
for epoca in range(1, 301):
    otimizador.zero_grad()
    saida = modelo(X)
    perda = criterio(saida, y)
    perda.backward()
    otimizador.step()

    if epoca % 50 == 0:
        acerto = (saida.argmax(dim=1) == y).float().mean().item()
        print(f"época {epoca:3d} | perda {perda.item():.4f} | acerto no treino {acerto:.0%}")


# ======================================================================
# PREVISÃO
# ======================================================================
# Codifica a pessoa do mesmo jeito que no treino. no_grad desliga o cálculo
# de gradientes e softmax transforma as pontuações em valores que somam 1.
def classificar(pessoa):
    modelo.eval()
    with torch.no_grad():
        x = torch.tensor([vetorizar(pessoa)], dtype=torch.float32)
        probs = torch.softmax(modelo(x), dim=1)[0]
    return {c: round(prob.item(), 3) for c, prob in zip(CATEGORIAS, probs)}


# ======================================================================
# TESTE COM PESSOAS NOVAS
# ======================================================================
# Nenhuma delas foi usada no treino. Rafael tem cor e cidade desconhecidas,
# então a previsão dele é menos confiável.
novas = [
    {"nome": "Gabriel", "idade": 28, "cor": "azul",    "cidade": "Campinas"},
    {"nome": "Paula",   "idade": 50, "cor": "verde",   "cidade": "Curitiba"},
    {"nome": "Rafael",  "idade": 24, "cor": "amarelo", "cidade": "Recife"},  # cor e cidade inéditas
]

print(f"\ntamanho do vetor: {X.shape[1]}")
for p in novas:
    probs = classificar(p)
    print(f"{p['nome']:8s} -> {max(probs, key=probs.get):8s} {probs}")