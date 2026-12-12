import pandas as pd
import numpy as np

from itertools import product
from time import perf_counter

from basicos import (
    PASTA_DADOS,
    PASTA_RESULTADOS,
    EPSILONS,
    CLUSTERS,
    ITERACOES,
    ALPHAS,
    K_PADRAO,
    T_PADRAO,
    ALPHA_PADRAO,
    LIMIAR,
    REPETICOES,
    SEED
)

from kmeans_baseline import (
    treino_kmeans,
    inicializar_centroides
)

from kmeans_DP import (
    dp_kmeans,
    calcular_orcamento
)

from metricas import avaliar


def configuracoes_experimentais():

    configuracoes = []

    for epsilon in EPSILONS:

        configuracoes.append({
            'experimento': 'E1',
            'epsilon': epsilon,
            'K': K_PADRAO,
            'T': T_PADRAO,
            'alpha': ALPHA_PADRAO
        })

    for epsilon, T in product(
        [1, 5, 10],
        ITERACOES
    ):

        configuracoes.append({
            'experimento': 'E2',
            'epsilon': epsilon,
            'K': K_PADRAO,
            'T': T,
            'alpha': ALPHA_PADRAO
        })

    for epsilon, K in product(
        [1, 5, 10],
        CLUSTERS
    ):

        configuracoes.append({
            'experimento': 'E3',
            'epsilon': epsilon,
            'K': K,
            'T': T_PADRAO,
            'alpha': ALPHA_PADRAO
        })

    for epsilon, alpha in product(
        [1, 5, 10],
        ALPHAS
    ):

        configuracoes.append({
            'experimento': 'E4',
            'epsilon': epsilon,
            'K': K_PADRAO,
            'T': T_PADRAO,
            'alpha': alpha
        })

    return configuracoes


def executar_experimentos(
    X,
    repeticoes=REPETICOES,
    experimentos=('E1', 'E2', 'E3', 'E4')
):

    X = np.asarray(X, dtype=float)

    d = X.shape[1]

    configuracoes = [
        c for c in configuracoes_experimentais()
        if c['experimento'] in experimentos
    ]

    total = len(configuracoes) * repeticoes

    raiz = np.random.SeedSequence(SEED)

    seeds_init, seeds_ruido = raiz.spawn(2)

    sementes_init = seeds_init.spawn(repeticoes)

    sementes_ruido = seeds_ruido.spawn(total)

    resultados = []

    cache_baseline = {}

    contador = 0

    for config in configuracoes:

        experimento = config['experimento']
        epsilon = config['epsilon']
        K = config['K']
        T = config['T']
        alpha = config['alpha']

        orcamento = calcular_orcamento(
            epsilon,
            T,
            d,
            alpha
        )

        for r in range(repeticoes):

            chave = (r, K, T)

            centroides_iniciais = inicializar_centroides(
                K,
                d,
                seed=sementes_init[r]
            )

            if chave not in cache_baseline:

                inicio = perf_counter()

                centroides_base, _ = treino_kmeans(
                    X,
                    K,
                    T,
                    centroides_iniciais=centroides_iniciais
                )

                tempo_base = (
                    perf_counter() - inicio
                )

                cache_baseline[chave] = (
                    centroides_base,
                    tempo_base
                )

            else:

                centroides_base, tempo_base = (
                    cache_baseline[chave]
                )

            inicio = perf_counter()

            centroides_dp = dp_kmeans(
                X,
                K,
                T,
                epsilon,
                alpha=alpha,
                limiar=LIMIAR,
                seed=sementes_ruido[contador],
                centroides_iniciais=centroides_iniciais
            )

            tempo_dp = (
                perf_counter() - inicio
            )

            metricas = avaliar(
                X,
                centroides_base,
                centroides_dp
            )

            resultados.append({
                **config,
                'repeticao': r + 1,
                'd': d,
                **orcamento,
                **metricas,
                'tempo_baseline': tempo_base,
                'tempo_privado': tempo_dp
            })

            contador += 1

            print(
                f'[{contador}/{total}] '
                f'{experimento} | '
                f'eps={epsilon} | '
                f'K={K} | T={T} | '
                f'alpha={alpha} | '
                f'ARI={metricas["ari"]:.4f}'
            )

        pd.DataFrame(resultados).to_csv(
            PASTA_RESULTADOS /
            'resultados_experimentos.csv',
            index=False
        )

    return pd.DataFrame(resultados)


def resumir_resultados(df):

    agrupadores = [
        'experimento',
        'epsilon',
        'K',
        'T',
        'alpha'
    ]

    metricas = [
        'sse_baseline',
        'sse_privado',
        'aumento_sse',
        'ari',
        'clusters_ativos_baseline',
        'clusters_ativos_privado',
        'tempo_baseline',
        'tempo_privado'
    ]

    resumo = (
        df.groupby(agrupadores)[metricas]
        .agg(['mean', 'std', 'median', 'count'])
    )

    resumo.columns = [
        f'{metrica}_{estatistica}'
        for metrica, estatistica in resumo.columns
    ]

    resumo = resumo.reset_index()

    resumo.to_csv(
        PASTA_RESULTADOS /
        'resumo_experimentos.csv',
        index=False
    )

    return resumo


if __name__ == '__main__':

    X = pd.read_csv(
    PASTA_DADOS / 'X_Normalizado.csv'
    )

    resultados = executar_experimentos(
        X,
        repeticoes=3,
        experimentos=('E1',)
    )

    resumir_resultados(resultados)