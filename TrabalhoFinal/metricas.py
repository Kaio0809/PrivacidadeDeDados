import numpy as np

from kmeans_baseline import prever_kmeans


def sse(X, centroides):

    _, distancias = prever_kmeans(
        X,
        centroides
    )

    return float(np.sum(distancias))


def combinacao2(n):

    n = np.asarray(n, dtype=np.float64)

    return n * (n - 1) / 2


def tabela_contingencia(rotulos_a, rotulos_b):

    rotulos_a = np.asarray(rotulos_a)
    rotulos_b = np.asarray(rotulos_b)

    if len(rotulos_a) != len(rotulos_b):
        raise ValueError('Rótulos com tamanhos diferentes.')

    _, a = np.unique(
        rotulos_a,
        return_inverse=True
    )

    _, b = np.unique(
        rotulos_b,
        return_inverse=True
    )

    tabela = np.zeros(
        (len(np.unique(a)), len(np.unique(b))),
        dtype=np.int64
    )

    np.add.at(tabela, (a, b), 1)

    return tabela


def adjusted_rand_index(rotulos_a, rotulos_b):

    tabela = tabela_contingencia(
        rotulos_a,
        rotulos_b
    )

    n = tabela.sum()

    if n < 2:
        return 1.0

    soma_celulas = combinacao2(
        tabela
    ).sum()

    soma_linhas = combinacao2(
        tabela.sum(axis=1)
    ).sum()

    soma_colunas = combinacao2(
        tabela.sum(axis=0)
    ).sum()

    total = combinacao2(n)

    esperado = (
        soma_linhas * soma_colunas
    ) / total

    maximo = (
        soma_linhas + soma_colunas
    ) / 2

    denominador = maximo - esperado

    if denominador == 0:
        return 1.0

    return float(
        (soma_celulas - esperado) /
        denominador
    )


def aumento_sse(sse_base, sse_privado):

    if sse_base == 0:
        return np.nan

    return (
        (sse_privado - sse_base) /
        sse_base
    ) * 100


def avaliar(X, centroides_base, centroides_dp):

    rotulos_base, _ = prever_kmeans(
        X,
        centroides_base
    )

    rotulos_dp, _ = prever_kmeans(
        X,
        centroides_dp
    )

    sse_base = sse(
        X,
        centroides_base
    )

    sse_dp = sse(
        X,
        centroides_dp
    )

    ari = adjusted_rand_index(
        rotulos_base,
        rotulos_dp
    )

    return {
        'sse_baseline': sse_base,
        'sse_privado': sse_dp,
        'aumento_sse': aumento_sse(
            sse_base,
            sse_dp
        ),
        'ari': ari,
        'clusters_ativos_baseline': len(
            np.unique(rotulos_base)
        ),
        'clusters_ativos_privado': len(
            np.unique(rotulos_dp)
        )
    }