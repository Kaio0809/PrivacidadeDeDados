import argparse
import pandas as pd

import dados
import testes
import experimentos
import vizualizacoes

from basicos import (
    PASTA_DADOS,
    REPETICOES
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--rapido',
        action='store_true'
    )

    parser.add_argument(
        '--pular-dados',
        action='store_true'
    )

    parser.add_argument(
        '--somente-graficos',
        action='store_true'
    )

    args = parser.parse_args()

    if args.somente_graficos:

        vizualizacoes.executar()

        return

    testes.executar()

    if args.pular_dados:

        X = pd.read_csv(
            PASTA_DADOS / 'X_Normalizado.csv'
        )

    else:

        X, _ = dados.executar()

    if args.rapido:

        resultados = experimentos.executar_experimentos(
            X,
            repeticoes=3,
            experimentos=('E1',)
        )

    else:

        resultados = experimentos.executar_experimentos(
            X,
            repeticoes=REPETICOES
        )

    resumo = experimentos.resumir_resultados(
        resultados
    )

    print('\n===== RESUMO =====')

    print(resumo.round(4).to_string(index=False))

    vizualizacoes.executar()


if __name__ == '__main__':
    main()