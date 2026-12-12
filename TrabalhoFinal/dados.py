import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from basicos import (
    PASTA_DADOS,
    PASTA_RESULTADOS,
    PASTA_EDA,
    ATRIBUTOS,
    TARGET,
    MINIMO,
    MAXIMO
)


def carregar_dados():

    arquivo = PASTA_DADOS / 'california_housing.csv'

    if arquivo.exists():

        df = pd.read_csv(arquivo)

    else:

        from sklearn.datasets import fetch_california_housing

        houses = fetch_california_housing(as_frame=True)

        df = houses.frame

        df.to_csv(arquivo, index=False)

    X = df[ATRIBUTOS].copy()
    y = df[TARGET].copy()

    return df, X, y


def informacoes_dados(df, X, y):

    with open(
        PASTA_RESULTADOS / 'dados.txt',
        'w',
        encoding='utf-8'
    ) as f:

        f.write('Dados - California Housing\n\n')

        f.write(f'Dataset: {df.shape}\n')
        f.write(f'X: {X.shape}\n')
        f.write(f'y: {y.shape}\n\n')

        f.write(f'{df.head()}\n\n')

        f.write('Tipos de dados:\n')
        f.write(f'{df.dtypes}\n\n')

        f.write('Valores ausentes:\n')
        f.write(f'{df.isna().sum()}\n\n')

        f.write(
            f'Registros duplicados: '
            f'{df.duplicated().sum()}\n'
        )


def preprocessamento(X):

    minimo = MINIMO.reindex(X.columns)
    maximo = MAXIMO.reindex(X.columns)

    if minimo.isna().any() or maximo.isna().any():
        raise ValueError('Existem atributos sem limites públicos.')

    if (maximo <= minimo).any():
        raise ValueError('Limites públicos inválidos.')

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError('Dados originais não finitos.')

    X_clipping = X.clip(
        lower=minimo,
        upper=maximo,
        axis=1
    )

    X_normalizado = (
        (X_clipping - minimo) /
        (maximo - minimo)
    )

    if not np.isfinite(X_normalizado.to_numpy()).all():
        raise ValueError('Dados normalizados não finitos.')

    assert X_normalizado.shape == X.shape

    assert X_normalizado.ge(0).all().all()

    assert X_normalizado.le(1).all().all()

    X_clipping.to_csv(
        PASTA_DADOS / 'X_Clipping.csv',
        index=False
    )

    X_normalizado.to_csv(
        PASTA_DADOS / 'X_Normalizado.csv',
        index=False
    )

    return X_clipping, X_normalizado


def analisar_clipping(X):

    minimo = MINIMO.reindex(X.columns)
    maximo = MAXIMO.reindex(X.columns)

    abaixo = X.lt(minimo, axis=1).sum()
    acima = X.gt(maximo, axis=1).sum()

    resumo = pd.DataFrame({
        'minimo_publico': minimo,
        'maximo_publico': maximo,
        'abaixo_limite': abaixo,
        'acima_limite': acima
    })

    resumo['total_alterado'] = abaixo + acima

    resumo['percentual_alterado'] = (
        resumo['total_alterado'] / len(X)
    ) * 100

    resumo.to_csv(
        PASTA_RESULTADOS / 'clipping.csv',
        index_label='atributo'
    )

    print('\n===== ANÁLISE DO CLIPPING =====')

    print(resumo.round(4))

    return resumo


def analise_exploratoria(X, y):

    with open(
        PASTA_RESULTADOS / 'analiseExploratoria.txt',
        'w',
        encoding='utf-8'
    ) as f:

        f.write('Análise Exploratória\n\n')

        f.write(f'X:\n{X.describe()}\n\n')

        f.write(f'y:\n{y.describe()}\n')


def histogramas(df):

    for coluna in df.columns:

        plt.figure(figsize=(8, 5))

        sns.histplot(
            df[coluna],
            bins=30,
            kde=True,
            color='steelblue',
            edgecolor='grey'
        )

        plt.title(f'Distribuição de {coluna}')

        plt.xlabel(coluna)

        plt.ylabel('Frequência')

        plt.tight_layout()

        plt.savefig(
            PASTA_EDA / f'hist_{coluna}.png',
            dpi=200
        )

        plt.close()


def boxplots(df):

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(14, 10)
    )

    for ax, coluna in zip(axes.flat, df.columns):

        sns.boxplot(
            y=df[coluna],
            ax=ax,
            color='steelblue'
        )

        ax.set_title(coluna)

    plt.tight_layout()

    plt.savefig(
        PASTA_EDA / 'boxplots.png',
        dpi=200
    )

    plt.close()


def violinos(df):

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(14, 10)
    )

    for ax, coluna in zip(axes.flat, df.columns):

        sns.violinplot(
            y=df[coluna],
            ax=ax,
            color='steelblue',
            cut=0
        )

        ax.set_title(coluna)

    plt.tight_layout()

    plt.savefig(
        PASTA_EDA / 'violins_todos.png',
        dpi=200
    )

    plt.close()


def matriz_correlacao(df):

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        df.corr(),
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        vmin=-1,
        vmax=1,
        square=True
    )

    plt.title('Matriz de correlação')

    plt.tight_layout()

    plt.savefig(
        PASTA_EDA / 'matriz_correlacao.png',
        dpi=200
    )

    plt.close()


def histogramas_normalizados(X):

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(12, 12)
    )

    for ax, coluna in zip(axes.flat, X.columns):

        sns.histplot(
            X[coluna],
            bins=30,
            ax=ax,
            color='steelblue'
        )

        ax.set_title(coluna)
        ax.set_xlim(0, 1)

    plt.tight_layout()

    plt.savefig(
        PASTA_EDA / 'histogramas_normalizados.png',
        dpi=200
    )

    plt.close()


def grafico_clipping(resumo):

    dados = resumo.sort_values(
        'percentual_alterado',
        ascending=False
    )

    plt.figure(figsize=(10, 5))

    ax = sns.barplot(
        data=dados.reset_index(),
        x='percentual_alterado',
        y='index',
        color='steelblue'
    )

    ax.bar_label(
        ax.containers[0],
        fmt='%.2f%%',
        padding=3
    )

    plt.xlabel('Percentual de observações alteradas')
    plt.ylabel('Atributo')
    plt.title('Impacto dos limites públicos')

    plt.tight_layout()

    plt.savefig(
        PASTA_EDA / 'impacto_clipping.png',
        dpi=200
    )

    plt.close()


def executar():

    df, X, y = carregar_dados()

    informacoes_dados(df, X, y)

    X_clipping, X_normalizado = preprocessamento(X)

    y.to_csv(
        PASTA_DADOS / 'target.csv',
        index=False
    )

    resumo_clipping = analisar_clipping(X)

    analise_exploratoria(X, y)

    histogramas(df)
    boxplots(df)
    violinos(df)
    matriz_correlacao(df)

    histogramas_normalizados(X_normalizado)

    grafico_clipping(resumo_clipping)

    print('\n===== PRÉ-PROCESSAMENTO CONCLUÍDO =====')

    print(f'Dataset original: {df.shape}')

    print(f'X original: {X.shape}')

    print(f'X clipping: {X_clipping.shape}')

    print(f'X normalizado: {X_normalizado.shape}')

    print(f'y: {y.shape}')

    print('\nValores ausentes:')

    print(X_normalizado.isna().sum())

    return X_normalizado, y


if __name__ == '__main__':
    executar()