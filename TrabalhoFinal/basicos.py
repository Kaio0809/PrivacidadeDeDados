import pandas as pd

from pathlib import Path

BASE = Path(__file__).resolve().parent

PASTA_DADOS = BASE / 'datasets'
PASTA_RESULTADOS = BASE / 'resultados'
PASTA_GRAFICOS = BASE / 'graficos'
PASTA_EDA = PASTA_GRAFICOS / 'exploratoria'
PASTA_EXPERIMENTOS = PASTA_GRAFICOS / 'experimentos'

for pasta in [
    PASTA_DADOS,
    PASTA_RESULTADOS,
    PASTA_GRAFICOS,
    PASTA_EDA,
    PASTA_EXPERIMENTOS
]:
    pasta.mkdir(parents=True, exist_ok=True)

ATRIBUTOS = [
    'MedInc',
    'HouseAge',
    'AveRooms',
    'AveBedrms',
    'Population',
    'AveOccup',
    'Latitude',
    'Longitude'
]

TARGET = 'MedHouseVal'

MINIMO = pd.Series({
    'MedInc': 0,
    'HouseAge': 0,
    'AveRooms': 0,
    'AveBedrms': 0,
    'Population': 0,
    'AveOccup': 0,
    'Latitude': 32,
    'Longitude': -125
})

MAXIMO = pd.Series({
    'MedInc': 20,
    'HouseAge': 60,
    'AveRooms': 20,
    'AveBedrms': 5,
    'Population': 10000,
    'AveOccup': 20,
    'Latitude': 43,
    'Longitude': -114
})

EPSILONS = [0.1, 0.5, 1, 5, 10, 50, 100]

CLUSTERS = [3, 5, 8, 10]

ITERACOES = [10, 20, 40, 60]

ALPHAS = [0.25, 0.50, 0.75, 0.90]

K_PADRAO = 7
T_PADRAO = 15
ALPHA_PADRAO = 0.5
LIMIAR = 1.0

REPETICOES = 30
SEED = 42