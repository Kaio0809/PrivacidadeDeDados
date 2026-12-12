import pandas as pd

from basicos import PASTA_RESULTADOS

df = pd.read_csv(
    PASTA_RESULTADOS /
    'resumo_experimentos.csv'
)

df['utilidade_aceitavel'] = (
    (df['ari_mean'] >= 0.8) &
    (df['aumento_sse_mean'] <= 10)
)

colunas = [
    'epsilon',
    'K',
    'T',
    'alpha',
    'ari_mean',
    'ari_std',
    'aumento_sse_mean',
    'aumento_sse_std',
    'utilidade_aceitavel'
]

print('\n===== EXPERIMENTO PRINCIPAL =====')

e1 = df[df['experimento'] == 'E1']

print(e1[colunas].round(4).to_string(index=False))

aceitaveis = e1[e1['utilidade_aceitavel']]

if aceitaveis.empty:

    print(
        '\nNenhum epsilon avaliado '
        'atendeu aos critérios propostos.'
    )

else:

    melhor = aceitaveis.sort_values(
        'epsilon'
    ).iloc[0]

    print(
        f'\nMenor epsilon com utilidade aceitável: '
        f'{melhor["epsilon"]}'
    )

for experimento in ['E2', 'E3', 'E4']:

    dados = df[df['experimento'] == experimento]

    print(f'\n===== {experimento} =====')

    print(
        dados[colunas]
        .sort_values(
            ['epsilon', 'ari_mean'],
            ascending=[True, False]
        )
        .round(4)
        .to_string(index=False)
    )

df.to_csv(
    PASTA_RESULTADOS /
    'analise_utilidade.csv',
    index=False
)