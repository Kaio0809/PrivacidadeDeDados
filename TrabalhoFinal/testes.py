import numpy as np

from kmeans_baseline import (
    treino_kmeans,
    prever_kmeans,
    inicializar_centroides,
    estatisticas_clusters
)

from kmeans_DP import (
    dp_kmeans,
    calcular_orcamento
)

from metricas import (
    sse,
    adjusted_rand_index
)


def teste_ari():

    a = [0, 0, 1, 1, 2, 2]
    b = [2, 2, 0, 0, 1, 1]

    assert np.isclose(
        adjusted_rand_index(a, b),
        1
    )

    a = [0, 0, 1, 1]
    b = [0, 1, 0, 1]

    assert np.isclose(
        adjusted_rand_index(a, b),
        -0.5
    )

    print('ARI: OK')


def teste_sse():

    X = np.array([
        [0, 0],
        [0, 1]
    ])

    centros = np.array([
        [0, 0]
    ])

    assert np.isclose(
        sse(X, centros),
        1.0
    )

    print('SSE: OK')


def teste_sensibilidade():

    X = np.array([
        [0.2, 0.3],
        [0.8, 0.9],
        [0.3, 0.2]
    ])

    centros = np.array([
        [0.0, 0.0],
        [1.0, 1.0]
    ])

    X_novo = np.vstack([
        X,
        [1, 1]
    ])

    labels, _ = prever_kmeans(X, centros)

    labels_novo, _ = prever_kmeans(
        X_novo,
        centros
    )

    S, n = estatisticas_clusters(
        X,
        labels,
        2
    )

    S_novo, n_novo = estatisticas_clusters(
        X_novo,
        labels_novo,
        2
    )

    assert np.abs(n_novo - n).sum() == 1

    assert np.isclose(
        np.abs(S_novo - S).sum(),
        2
    )

    print('Sensibilidade: OK')


def teste_orcamento():

    epsilon = 5
    T = 20
    d = 8

    for alpha in [0.25, 0.5, 0.75, 0.9]:

        o = calcular_orcamento(
            epsilon,
            T,
            d,
            alpha
        )

        total = T * (
            o['epsilon_soma'] +
            o['epsilon_contagem']
        )

        assert np.isclose(
            total,
            epsilon
        )

    print('Orçamento de privacidade: OK')


def teste_dp():

    rng = np.random.default_rng(42)

    X = rng.uniform(
        0,
        1,
        size=(500, 8)
    )

    centroides = dp_kmeans(
        X,
        K=5,
        T=10,
        epsilon=0.1,
        seed=42
    )

    assert centroides.shape == (5, 8)

    assert np.isfinite(
        centroides
    ).all()

    assert (centroides >= 0).all()

    assert (centroides <= 1).all()

    print('Centroides privados: OK')


def teste_clusters_vazios():

    X = np.zeros((20, 3))

    centroides = dp_kmeans(
        X,
        K=10,
        T=5,
        epsilon=0.1,
        seed=42
    )

    assert np.isfinite(
        centroides
    ).all()

    assert centroides.shape == (10, 3)

    print('Clusters vazios: OK')


def teste_ruido_baixo():

    rng = np.random.default_rng(42)

    X = np.vstack([
        rng.normal(
            0.2, 0.02,
            size=(500, 2)
        ),
        rng.normal(
            0.8, 0.02,
            size=(500, 2)
        )
    ])

    X = np.clip(
        X, 0, 1
    )

    iniciais = np.array([
        [0.1, 0.1],
        [0.9, 0.9]
    ])

    base, _ = treino_kmeans(
        X,
        K=2,
        T=10,
        centroides_iniciais=iniciais
    )

    privado = dp_kmeans(
        X,
        K=2,
        T=10,
        epsilon=1e8,
        seed=123,
        centroides_iniciais=iniciais
    )

    assert np.allclose(
        base,
        privado,
        atol=1e-4
    )

    print('Aproximação com ruído baixo: OK')


def executar():

    teste_ari()
    teste_sse()
    teste_sensibilidade()
    teste_orcamento()
    teste_dp()
    teste_clusters_vazios()
    teste_ruido_baixo()

    print('\nTodos os testes passaram.')


if __name__ == '__main__':
    executar()