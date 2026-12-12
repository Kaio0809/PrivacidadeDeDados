import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from basicos import (
    PASTA_RESULTADOS,
    PASTA_EXPERIMENTOS
)

sns.set_theme(style='whitegrid')


def salvar(nome):

    plt.tight_layout()

    plt.savefig(
        PASTA_EXPERIMENTOS / f'{nome}.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()


def grafico_sse(df):

    dados = df[df['experimento'] == 'E1']

    resumo = dados.groupby('epsilon').agg(
        sse_media=('sse_privado', 'mean'),
        sse_dp=('sse_privado', 'std'),
        baseline=('sse_baseline', 'mean')
    )

    plt.figure(figsize=(9, 5))

    plt.errorbar(
        resumo.index,
        resumo['sse_media'],
        yerr=resumo['sse_dp'],
        marker='o',
        capsize=4,
        label='DP-Lloyd'
    )

    plt.axhline(
        resumo['baseline'].mean(),
        color='black',
        linestyle='--',
        label='K-Means tradicional'
    )

    plt.xscale('log')
    plt.xlabel('Epsilon')
    plt.ylabel('SSE')
    plt.title('Inércia em função do orçamento de privacidade')
    plt.legend()

    salvar('E1_sse_epsilon')


def grafico_ari(df):

    dados = df[df['experimento'] == 'E1']

    resumo = dados.groupby('epsilon')['ari'].agg(
        ['mean', 'std']
    )

    plt.figure(figsize=(9, 5))

    plt.errorbar(
        resumo.index,
        resumo['mean'],
        yerr=resumo['std'],
        marker='o',
        capsize=4,
        color='steelblue'
    )

    plt.axhline(
        1,
        color='black',
        linestyle='--',
        label='Concordância perfeita'
    )

    plt.axhline(
        0.8,
        color='green',
        linestyle=':',
        label='Limiar proposto'
    )

    plt.xscale('log')
    plt.xlabel('Epsilon')
    plt.ylabel('ARI')
    plt.title('Concordância entre os agrupamentos')
    plt.legend()

    salvar('E1_ari_epsilon')


def grafico_aumento_sse(df):

    dados = df[df['experimento'] == 'E1']

    resumo = dados.groupby('epsilon')['aumento_sse'].agg(
        ['mean', 'std']
    )

    plt.figure(figsize=(9, 5))

    plt.errorbar(
        resumo.index,
        resumo['mean'],
        yerr=resumo['std'],
        marker='o',
        capsize=4
    )

    plt.axhline(
        0,
        linestyle='--',
        color='black'
    )

    plt.axhline(
        10,
        linestyle=':',
        color='green',
        label='Limiar proposto de 10%'
    )

    plt.xscale('log')
    plt.xlabel('Epsilon')
    plt.ylabel('Aumento da SSE (%)')
    plt.title('Perda percentual de utilidade')
    plt.legend()

    salvar('E1_aumento_sse')


def boxplots(df):

    dados = df[df['experimento'] == 'E1']

    for metrica in [
        'ari',
        'sse_privado',
        'aumento_sse'
    ]:

        plt.figure(figsize=(10, 5))

        sns.boxplot(
            data=dados,
            x='epsilon',
            y=metrica,
            color='steelblue'
        )

        sns.stripplot(
            data=dados,
            x='epsilon',
            y=metrica,
            color='black',
            alpha=0.25,
            size=3
        )

        plt.xlabel('Epsilon')
        plt.ylabel(metrica)
        plt.title(f'Distribuição de {metrica}')

        salvar(f'E1_boxplot_{metrica}')


def impacto_hiperparametro(
    df,
    experimento,
    parametro,
    titulo
):

    dados = df[
        df['experimento'] == experimento
    ]

    if dados.empty:
        return

    for metrica in [
        'ari',
        'aumento_sse'
    ]:

        plt.figure(figsize=(9, 5))

        sns.lineplot(
            data=dados,
            x=parametro,
            y=metrica,
            hue='epsilon',
            style='epsilon',
            markers=True,
            dashes=False,
            errorbar='sd',
            palette='viridis'
        )

        plt.title(titulo)
        plt.xlabel(parametro)
        plt.ylabel(metrica)
        plt.legend(title='Epsilon')

        salvar(
            f'{experimento}_{parametro}_{metrica}'
        )


def heatmap_hiperparametro(
    df,
    experimento,
    parametro
):

    dados = df[
        df['experimento'] == experimento
    ]

    if dados.empty:
        return

    for metrica in ['ari', 'aumento_sse']:

        tabela = dados.pivot_table(
            index='epsilon',
            columns=parametro,
            values=metrica,
            aggfunc='mean'
        )

        plt.figure(figsize=(8, 5))

        sns.heatmap(
            tabela,
            annot=True,
            fmt='.3f',
            cmap='viridis'
        )

        plt.title(
            f'{metrica} médio: Epsilon × {parametro}'
        )

        plt.xlabel(parametro)
        plt.ylabel('Epsilon')

        salvar(
            f'{experimento}_heatmap_{metrica}'
        )


def clusters_ativos(df):

    dados = df[df['experimento'] == 'E1']

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=dados,
        x='epsilon',
        y='clusters_ativos_privado',
        color='steelblue'
    )

    plt.xlabel('Epsilon')
    plt.ylabel('Quantidade de clusters ativos')
    plt.title('Clusters efetivamente ocupados')

    salvar('E1_clusters_ativos')


def tempo_execucao(df):

    dados = df[df['experimento'] == 'E1']

    resumo = dados.groupby('epsilon').agg(
        baseline=('tempo_baseline', 'mean'),
        privado=('tempo_privado', 'mean')
    )

    resumo.plot(
        kind='bar',
        figsize=(10, 5)
    )

    plt.xlabel('Epsilon')
    plt.ylabel('Tempo em segundos')
    plt.title('Comparação do tempo de execução')

    salvar('E1_tempo_execucao')


def executar():

    df = pd.read_csv(
        PASTA_RESULTADOS /
        'resultados_experimentos.csv'
    )

    if 'E1' in df['experimento'].values:

        grafico_sse(df)
        grafico_ari(df)
        grafico_aumento_sse(df)
        boxplots(df)
        clusters_ativos(df)
        tempo_execucao(df)

    impacto_hiperparametro(
        df,
        'E2',
        'T',
        'Impacto do número de iterações'
    )

    impacto_hiperparametro(
        df,
        'E3',
        'K',
        'Impacto do número de clusters'
    )

    impacto_hiperparametro(
        df,
        'E4',
        'alpha',
        'Impacto da distribuição do orçamento'
    )

    heatmap_hiperparametro(df, 'E2', 'T')
    heatmap_hiperparametro(df, 'E3', 'K')
    heatmap_hiperparametro(df, 'E4', 'alpha')

    print('Gráficos gerados com sucesso.')


if __name__ == '__main__':
    executar()