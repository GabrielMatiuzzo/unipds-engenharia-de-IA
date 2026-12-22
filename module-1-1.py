"""Classificação de pessoas em categorias com PyTorch.

Vetor de cada pessoa: [idade normalizada | cor (one-hot) | cidade (one-hot) | letras do nome]

Instalação:  pip install torch
Execução:    python classificacao_pessoas.py
"""
import string
import unicodedata

import torch
from torch import nn

torch.manual_seed(42)

# ---------------------------------------------------------------- dados de treino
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

# ---------------------------------------------------------------- vocabulários
CORES = sorted({p["cor"] for p in pessoas})
CIDADES = sorted({p["cidade"] for p in pessoas})
CATEGORIAS = sorted({p["categoria"] for p in pessoas})

# Mínimo e máximo vêm SOMENTE do treino e são reaproveitados na previsão
IDADE_MIN = min(p["idade"] for p in pessoas)
IDADE_MAX = max(p["idade"] for p in pessoas)


# ---------------------------------------------------------------- codificação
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


X = torch.tensor([vetorizar(p) for p in pessoas], dtype=torch.float32)
y = torch.tensor([CATEGORIAS.index(p["categoria"]) for p in pessoas])

# ---------------------------------------------------------------- modelo
modelo = nn.Sequential(
    nn.Linear(X.shape[1], 16),
    nn.ReLU(),
    nn.Linear(16, len(CATEGORIAS)),  # sem softmax: a CrossEntropyLoss já aplica
)

criterio = nn.CrossEntropyLoss()
otimizador = torch.optim.Adam(modelo.parameters(), lr=0.01, weight_decay=1e-3)

# ---------------------------------------------------------------- treino
for epoca in range(1, 301):
    otimizador.zero_grad()
    saida = modelo(X)
    perda = criterio(saida, y)
    perda.backward()
    otimizador.step()

    if epoca % 50 == 0:
        acerto = (saida.argmax(dim=1) == y).float().mean().item()
        print(f"época {epoca:3d} | perda {perda.item():.4f} | acerto no treino {acerto:.0%}")


# ---------------------------------------------------------------- previsão
def classificar(pessoa):
    modelo.eval()
    with torch.no_grad():
        x = torch.tensor([vetorizar(pessoa)], dtype=torch.float32)
        probs = torch.softmax(modelo(x), dim=1)[0]
    return {c: round(prob.item(), 3) for c, prob in zip(CATEGORIAS, probs)}


novas = [
    {"nome": "Gabriel", "idade": 28, "cor": "azul",    "cidade": "Campinas"},
    {"nome": "Paula",   "idade": 50, "cor": "verde",   "cidade": "Curitiba"},
    {"nome": "Rafael",  "idade": 24, "cor": "amarelo", "cidade": "Recife"},  # cor e cidade inéditas
]

print(f"\ntamanho do vetor: {X.shape[1]}")
for p in novas:
    probs = classificar(p)
    print(f"{p['nome']:8s} -> {max(probs, key=probs.get):8s} {probs}")