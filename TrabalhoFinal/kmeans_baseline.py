import pandas as pd
import numpy as np


minimo = pd.Series({
    'MedInc': 0,
    'HouseAge': 0,
    'AveRooms': 3,
    'AveBedrms': 0,
    'Population': 2,
    'AveOccup': 1,
    'Latitude': 32.5,
    'Longitude': -124.5,
    'MedHouseVal': 2
})
maximo = pd.Series({
    'MedInc': 15,
    'HouseAge': 50,
    'AveRooms': 100,
    'AveBedrms': 50,
    'Population': 2500,
    'AveOccup': 20,
    'Latitude': 42,
    'Longitude': -114,
    'MedHouseVal': 8
})


def treino_kmeans(dados, c, distancia, n=1000):
    rng = np.random.default_rng(c * n)
    
    X = dados.to_numpy()
    n_amostras, n_dims = X.shape
    
    minimo = X.min(axis=0)
    maximo = X.max(axis=0)
    
    centroides = rng.uniform(low=minimo, high=maximo, size=(c, n_dims))
    
    for _ in range(n):
        grupos = {i: [] for i in range(c)}
        
        for ponto in X:
            gp = 0
            dgp = float('inf')
            
            for idx, centro in enumerate(centroides):
                d = distancia(centro, ponto)
                if d < dgp:
                    dgp = d
                    gp = idx
                    
            grupos[gp].append(ponto)
            
        novos_centroides = np.zeros_like(centroides)
        for idx in range(c):
            if len(grupos[idx]) > 0:
                novos_centroides[idx] = np.mean(grupos[idx], axis=0)
            else:
                novos_centroides[idx] = X[rng.integers(0, n_amostras)]
                
        if np.allclose(centroides, novos_centroides):
            break
            
        centroides = novos_centroides

    return centroides, grupos

    


import numpy as np

def prever_kmeans(novos_dados, centroides, distancia):
    """
    Atribui cada ponto em 'novos_dados' ao centroide mais próximo.
    
    Retorna:
    - rotulos: array 1D de inteiros (0 até c-1) com o índice do cluster de cada ponto
    - distancias_minimas: array 1D com a distância de cada ponto ao seu centroide
    """
    X = novos_dados.to_numpy() if hasattr(novos_dados, "to_numpy") else np.asarray(novos_dados)
    n_amostras = X.shape[0]
    
    rotulos = np.zeros(n_amostras, dtype=int)
    distancias_minimas = np.zeros(n_amostras, dtype=float)
    
    for i, ponto in enumerate(X):
        melhor_idx = 0
        menor_dist = float('inf')
        
        for idx, centro in enumerate(centroides):
            d = distancia(centro, ponto)
            if d < menor_dist:
                menor_dist = d
                melhor_idx = idx
                
        rotulos[i] = melhor_idx
        distancias_minimas[i] = menor_dist
        
    return rotulos, distancias_minimas

