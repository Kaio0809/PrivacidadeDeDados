import numpy as np


def inicializar_centroides(K, d, seed=None):

    rng = np.random.default_rng(seed)

    return rng.uniform(
        low=0.0,
        high=1.0,
        size=(K, d)
    )


def distancias_quadraticas(X, centroides):

    X = np.asarray(X, dtype=float)

    centroides = np.asarray(
        centroides,
        dtype=float
    )

    normas_X = np.sum(
        X ** 2,
        axis=1,
        keepdims=True
    )

    normas_centroides = np.sum(
        centroides ** 2,
        axis=1
    )

    distancias = (
        normas_X +
        normas_centroides -
        2 * (X @ centroides.T)
    )

    return np.maximum(distancias, 0.0)


def prever_kmeans(X, centroides):

    distancias = distancias_quadraticas(
        X,
        centroides
    )

    rotulos = np.argmin(
        distancias,
        axis=1
    )

    distancias_minimas = distancias[
        np.arange(len(rotulos)),
        rotulos
    ]

    return rotulos, distancias_minimas


def estatisticas_clusters(X, rotulos, K):

    d = X.shape[1]

    contagens = np.bincount(
        rotulos,
        minlength=K
    )

    somas = np.zeros(
        (K, d),
        dtype=float
    )

    np.add.at(somas, rotulos, X)

    return somas, contagens


def treino_kmeans(
    dados,
    K,
    T=20,
    seed=None,
    centroides_iniciais=None
):

    X = np.asarray(dados, dtype=float)

    if X.ndim != 2 or len(X) == 0:
        raise ValueError('Dataset inválido.')

    if K < 1 or T < 1:
        raise ValueError('K e T devem ser positivos.')

    if not np.isfinite(X).all():
        raise ValueError('Dados não finitos.')

    N, d = X.shape

    if centroides_iniciais is None:

        centroides = inicializar_centroides(
            K, d, seed
        )

    else:

        centroides = np.asarray(
            centroides_iniciais,
            dtype=float
        ).copy()

    if centroides.shape != (K, d):
        raise ValueError('Centroides iniciais inválidos.')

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

        mascara = contagens > 0

        centroides[mascara] = (
            somas[mascara] /
            contagens[mascara, None]
        )

    rotulos, distancias = prever_kmeans(
        X,
        centroides
    )

    return centroides, rotulos