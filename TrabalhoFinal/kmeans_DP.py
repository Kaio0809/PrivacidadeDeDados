import numpy as np

def dp_kmeans(D, K, T, epsilon, distancia, limiar=1.0, seed=42):
    """
    Implementação do DP-K-means para dataset normalizado em [0, 1]^d.

    Parâmetros:
    - D: array NumPy ou DataFrame (N, d) com dados normalizados em [0, 1]
    - K: número de clusters
    - T: número de iterações
    - epsilon: orçamento total de privacidade
    - distancia: função distancia(centroide, ponto) -> float
    - limiar: valor mínimo da contagem perturbada para atualizar o centroide
    - seed: semente para reprodutibilidade
    """
    rng = np.random.default_rng(seed)
    
    X = D.to_numpy() if hasattr(D, "to_numpy") else np.asarray(D, dtype=float)
    X = np.clip(X, 0.0, 1.0)
    N, d = X.shape

    centroides = rng.uniform(low=0.0, high=1.0, size=(K, d))

    epsilon_soma = epsilon / (2.0 * T)
    epsilon_contagem = epsilon / (2.0 * T)

    escala_soma = d / epsilon_soma
    escala_contagem = 1.0 / epsilon_contagem

    for t in range(T):
        grupos = {k: [] for k in range(K)}
        for ponto in X:
            melhor_k = 0
            menor_dist = float("inf")
            for k in range(K):
                dist = distancia(centroides[k], ponto)
                if dist < menor_dist:
                    menor_dist = dist
                    melhor_k = k
            grupos[melhor_k].append(ponto)

        novos_centroides = np.copy(centroides)
        for k in range(K):
            pontos_k = grupos[k]
            n_k = len(pontos_k)

            if n_k > 0:
                S_k = np.sum(pontos_k, axis=0)
            else:
                S_k = np.zeros(d, dtype=float)

            S_k_priv = S_k + rng.laplace(loc=0.0, scale=escala_soma, size=d)
            n_k_priv = n_k + rng.laplace(loc=0.0, scale=escala_contagem)

            if n_k_priv > limiar:
                novo_c = S_k_priv / n_k_priv
                novos_centroides[k] = np.clip(novo_c, 0.0, 1.0)
            else:
                novos_centroides[k] = centroides[k]

        centroides = novos_centroides

    return centroides



import numpy as np

def prever_dp_kmeans(D_novo, centroides_norm, distancia, min_pub=None, max_pub=None):
    """
    Prediz o cluster de novos pontos usando os centroides privados normalizados.

    Parâmetros:
    - D_novo: array ou DataFrame (M, d) com os novos pontos.
    - centroides_norm: array (K, d) retornado por dp_kmeans em [0, 1]^d.
    - distancia: mesma função distancia(centroide, ponto) usada no treino.
    - min_pub, max_pub: limites públicos (arrays de shape (d,)).
      * Se informados, D_novo está na escala original (ex: lat/lon) e será normalizado.
      * Se None, assume-se que D_novo já está normalizado em [0, 1]^d.

    Retorna:
    - rotulos: array (M,) com o índice do cluster (0 até K-1) de cada ponto.
    """
    X_novo = D_novo.to_numpy() if hasattr(D_novo, "to_numpy") else np.asarray(D_novo, dtype=float)

    if min_pub is not None and max_pub is not None:
        min_pub = np.asarray(min_pub, dtype=float)
        max_pub = np.asarray(max_pub, dtype=float)
        X_novo = np.clip((X_novo - min_pub) / (max_pub - min_pub), 0.0, 1.0)

    M = X_novo.shape[0]
    K = centroides_norm.shape[0]
    rotulos = np.zeros(M, dtype=int)

    for i in range(M):
        melhor_k = 0
        menor_dist = float("inf")
        for k in range(K):
            dist = distancia(centroides_norm[k], X_novo[i])
            if dist < menor_dist:
                menor_dist = dist
                melhor_k = k
        rotulos[i] = melhor_k

    return rotulos