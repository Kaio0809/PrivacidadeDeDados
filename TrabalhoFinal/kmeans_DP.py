import numpy as np

from kmeans_baseline import (
    inicializar_centroides,
    prever_kmeans,
    estatisticas_clusters
)


def calcular_orcamento(epsilon, T, d, alpha=0.5):

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Epsilon deve ser positivo e finito.')

    if T < 1 or d < 1:
        raise ValueError('T e d devem ser positivos.')

    if not 0 < alpha < 1:
        raise ValueError('Alpha deve pertencer a (0, 1).')

    epsilon_iteracao = epsilon / T

    epsilon_soma = alpha * epsilon_iteracao

    epsilon_contagem = (
        1 - alpha
    ) * epsilon_iteracao

    escala_soma = d / epsilon_soma

    escala_contagem = 1 / epsilon_contagem

    return {
        'epsilon_iteracao': epsilon_iteracao,
        'epsilon_soma': epsilon_soma,
        'epsilon_contagem': epsilon_contagem,
        'escala_soma': escala_soma,
        'escala_contagem': escala_contagem
    }


def dp_kmeans(
    D,
    K,
    T,
    epsilon,
    alpha=0.5,
    limiar=1.0,
    seed=None,
    centroides_iniciais=None
):

    rng = np.random.default_rng(seed)

    X = np.asarray(D, dtype=float)

    if X.ndim != 2 or len(X) == 0:
        raise ValueError('Dataset inválido.')

    if not np.isfinite(X).all():
        raise ValueError('Dados não finitos.')

    if K < 1 or T < 1:
        raise ValueError('K e T devem ser positivos.')

    if not np.isfinite(limiar) or limiar < 0:
        raise ValueError('Limiar inválido.')

    X = np.clip(X, 0.0, 1.0)

    N, d = X.shape

    if centroides_iniciais is None:

        centroides = rng.uniform(
            0.0,
            1.0,
            size=(K, d)
        )

    else:

        centroides = np.asarray(
            centroides_iniciais,
            dtype=float
        ).copy()

    if centroides.shape != (K, d):
        raise ValueError('Centroides iniciais inválidos.')

    if not np.isfinite(centroides).all():
        raise ValueError('Centroides não finitos.')

    centroides = np.clip(
        centroides,
        0.0,
        1.0
    )

    orcamento = calcular_orcamento(
        epsilon,
        T,
        d,
        alpha
    )

    escala_soma = orcamento['escala_soma']

    escala_contagem = orcamento['escala_contagem']

    for _ in range(T):

        rotulos, _ = prever_kmeans(
            X,
            centroides
        )

        somas, contagens = estatisticas_clusters(
            X,
            rotulos,
            K
        )

        somas_privadas = somas + rng.laplace(
            loc=0.0,
            scale=escala_soma,
            size=(K, d)
        )

        contagens_privadas = contagens + rng.laplace(
            loc=0.0,
            scale=escala_contagem,
            size=K
        )

        mascara = contagens_privadas > limiar

        novos_centroides = centroides.copy()

        novos_centroides[mascara] = (
            somas_privadas[mascara] /
            contagens_privadas[mascara, None]
        )

        centroides = np.clip(
            novos_centroides,
            0.0,
            1.0
        )

    return centroides


def prever_dp_kmeans(D_novo, centroides):

    rotulos, _ = prever_kmeans(
        D_novo,
        centroides
    )

    return rotulos