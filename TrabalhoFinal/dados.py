import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from pathlib import Path

BASE = Path(__file__).resolve().parent

PASTA_DADOS = BASE / 'datasets'
PASTA_RESULTADOS = BASE / 'resultados'
PASTA_GRAFICOS = BASE / 'graficos'
PASTA_EDA = PASTA_GRAFICOS / 'exploratoria'
PASTA_EXPERIMENTOS = PASTA_GRAFICOS / 'experimentos'

for pasta in [
    PASTA_DADOS,
    PASTA_RESULTADOS,
    PASTA_GRAFICOS,
    PASTA_EDA,
    PASTA_EXPERIMENTOS
]:
    pasta.mkdir(parents=True, exist_ok=True)

ATRIBUTOS = [
    'MedInc',
    'HouseAge',
    'AveRooms',
    'AveBedrms',
    'Population',
    'AveOccup',
    'Latitude',
    'Longitude'
]

TARGET = 'MedHouseVal'

MINIMO = pd.Series({
    'MedInc': 0,
    'HouseAge': 0,
    'AveRooms': 1,
    'AveBedrms': 0,
    'Population': 2,
    'AveOccup': 1,
    'Latitude': 32,
    'Longitude': -125
})

MAXIMO = pd.Series({
    'MedInc': 20,
    'HouseAge': 60,
    'AveRooms': 30,
    'AveBedrms': 15,
    'Population': 10000,
    'AveOccup': 20,
    'Latitude': 43,
    'Longitude': -114
})


def carregar_dados():
    """
    Carrega a base de dados California Housing.

    Verifica inicialmente se a base já está armazenada
    localmente. Caso contrário, realiza o download por meio
    da biblioteca scikit-learn e salva os dados em formato
    CSV para utilização em execuções posteriores.

    Separa os oito atributos utilizados no agrupamento da
    variável resposta MedHouseVal, que será utilizada apenas
    na análise exploratória.

    Retorno
    -------
    df : pandas.DataFrame
        Base de dados completa, incluindo a variável resposta.

    X : pandas.DataFrame
        Conjunto dos oito atributos utilizados no agrupamento.

    y : pandas.Series
        Variável resposta correspondente ao valor mediano
        dos imóveis.

    Arquivos gerados
    ----------------
    datasets/california_housing.csv
        Base de dados original, caso ainda não exista
        localmente.
    """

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
    """
    Registra as informações gerais da base California Housing.

    A função apresenta as dimensões da base completa, dos
    atributos e da variável resposta, além das primeiras
    observações, dos tipos de dados e da quantidade de
    valores ausentes e registros duplicados.

    Essas informações permitem verificar a estrutura e a
    qualidade inicial da base antes do pré-processamento.

    Parâmetros
    ----------
    df : pandas.DataFrame
        Base de dados completa.

    X : pandas.DataFrame
        Conjunto de atributos utilizados no agrupamento.

    y : pandas.Series
        Variável resposta da base de dados.

    Arquivos gerados
    ----------------
    resultados/dados.txt
        Relatório textual com as informações gerais da base.

    Retorno
    -------
    None
    """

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
    """
    Realiza o clipping e a normalização dos atributos
    utilizando limites públicos previamente definidos.

    Inicialmente, verifica se todos os atributos possuem
    limites inferiores e superiores válidos e se os dados
    originais apresentam apenas valores finitos.

    O clipping restringe os valores de cada atributo ao
    intervalo definido pelas constantes MINIMO e MAXIMO.

    Após essa etapa, os atributos são normalizados para
    o intervalo [0, 1], utilizando a transformação:

        x_normalizado = (x_clipping - minimo) / (maximo - minimo)

    A utilização de limites fixos, independentes dos dados
    privados, permite estabelecer a contribuição máxima de
    cada registro e, consequentemente, limitar a sensibilidade
    das consultas utilizadas no DP-Lloyd.

    A normalização também evita que atributos com escalas
    maiores dominem o cálculo das distâncias euclidianas.

    Parâmetros
    ----------
    X : pandas.DataFrame
        Conjunto original de atributos numéricos.

    Retorno
    -------
    X_clipping : pandas.DataFrame
        Atributos após a aplicação dos limites inferiores
        e superiores.

    X_normalizado : pandas.DataFrame
        Atributos normalizados para o intervalo [0, 1].

    Exceções
    --------
    ValueError
        Caso existam atributos sem limites definidos,
        limites inválidos ou valores não finitos nos
        dados originais ou normalizados.

    AssertionError
        Caso a normalização altere as dimensões da base
        ou produza valores fora do intervalo [0, 1].

    Arquivos gerados
    ----------------
    datasets/X_Clipping.csv
        Conjunto de atributos após o clipping.

    datasets/X_Normalizado.csv
        Conjunto de atributos normalizados.
    """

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
    """
    Avalia o impacto dos limites públicos sobre os atributos
    originais da base de dados.

    Para cada atributo, calcula a quantidade de observações
    abaixo do limite inferior e acima do limite superior.

    A partir dessas contagens, determina o total e o percentual
    de valores que são alterados pela operação de clipping.

    O percentual de valores alterados é calculado por:

        percentual = 100 * total_alterado / numero_observacoes

    Essa análise permite verificar quanto os limites adotados
    modificam os dados originais e identificar os atributos
    mais afetados pelo pré-processamento.

    A análise é realizada individualmente por atributo,
    portanto uma mesma observação pode ser contabilizada
    em mais de uma coluna.

    Parâmetros
    ----------
    X : pandas.DataFrame
        Conjunto de atributos antes da aplicação do clipping.

    Retorno
    -------
    pandas.DataFrame
        Tabela contendo os limites públicos, as quantidades
        de valores fora dos limites, o total e o percentual
        de valores alterados para cada atributo.

    Arquivos gerados
    ----------------
    resultados/clipping.csv
        Resumo do impacto do clipping sobre cada atributo.
    """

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
    """
    Calcula as estatísticas descritivas dos atributos e da
    variável resposta da base de dados.

    Utiliza o método describe do pandas para obter a
    quantidade de observações válidas, média, desvio-padrão,
    valores mínimo e máximo e os quartis de cada variável.

    Essas estatísticas auxiliam na identificação de diferenças
    de escala, dispersão e possíveis valores extremos.

    Parâmetros
    ----------
    X : pandas.DataFrame
        Conjunto original de atributos utilizados no
        agrupamento.

    y : pandas.Series
        Variável resposta correspondente ao valor mediano
        dos imóveis.

    Arquivos gerados
    ----------------
    resultados/analiseExploratoria.txt
        Relatório textual com as estatísticas descritivas.

    Retorno
    -------
    None
    """

    with open(
        PASTA_RESULTADOS / 'analiseExploratoria.txt',
        'w',
        encoding='utf-8'
    ) as f:

        f.write('Análise Exploratória\n\n')

        f.write(f'X:\n{X.describe()}\n\n')

        f.write(f'y:\n{y.describe()}\n')


def histogramas(df):
    """
    Gera histogramas individuais para todas as variáveis
    presentes na base de dados.

    Cada histograma utiliza 30 intervalos de classe e inclui
    uma curva de estimação de densidade por kernel (KDE),
    que auxilia na visualização da distribuição dos valores.

    Os gráficos permitem identificar concentrações de
    observações, assimetrias, possíveis modalidades e
    valores extremos.

    As figuras são salvas em formato PNG com resolução
    de 200 DPI e fechadas após o salvamento.

    Parâmetros
    ----------
    df : pandas.DataFrame
        Base contendo as variáveis que serão representadas.

    Arquivos gerados
    ----------------
    graficos/exploratoria/hist_<coluna>.png
        Histograma individual de cada variável.

    Retorno
    -------
    None
    """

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


def matriz_correlacao(df):
    """
    Calcula e representa graficamente a matriz de correlação
    de Pearson entre as variáveis da base de dados.

    A matriz é apresentada por meio de um mapa de calor,
    utilizando uma escala de cores entre -1 e 1.

    Valores próximos de 1 indicam forte associação linear
    positiva, valores próximos de -1 indicam forte associação
    linear negativa e valores próximos de zero indicam
    ausência ou baixa intensidade de associação linear.

    Os coeficientes de correlação são exibidos nas células
    do gráfico com duas casas decimais.

    A visualização auxilia na identificação de relações
    entre os atributos e possíveis redundâncias nas
    informações utilizadas pelo agrupamento.

    Parâmetros
    ----------
    df : pandas.DataFrame
        Base contendo as variáveis numéricas analisadas.

    Arquivos gerados
    ----------------
    graficos/exploratoria/matriz_correlacao.png
        Mapa de calor da matriz de correlação de Pearson.

    Retorno
    -------
    None
    """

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


def grafico_clipping(resumo):
    """
    Gera um gráfico de barras horizontais para representar
    o impacto dos limites públicos sobre cada atributo.

    Os atributos são ordenados de forma decrescente pelo
    percentual de valores alterados durante o clipping.

    Cada barra apresenta o percentual de observações
    afetadas em seu respectivo atributo, permitindo comparar
    visualmente quais variáveis sofreram maiores modificações.

    A figura é salva em formato PNG com resolução de
    200 DPI.

    Parâmetros
    ----------
    resumo : pandas.DataFrame
        Tabela obtida pela função analisar_clipping,
        contendo os limites públicos e os percentuais
        de valores alterados por atributo.

    Arquivos gerados
    ----------------
    graficos/exploratoria/impacto_clipping.png
        Gráfico do percentual de observações alteradas
        pelo clipping em cada atributo.

    Retorno
    -------
    None
    """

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
    """
    Executa todas as etapas de carregamento, pré-processamento
    e análise exploratória da base California Housing.

    Etapas
    ------
    1. Carregamento da base de dados.
    2. Registro das informações gerais da base.
    3. Aplicação do clipping e da normalização.
    4. Avaliação do impacto dos limites públicos.
    5. Cálculo das estatísticas descritivas.
    6. Geração dos histogramas das variáveis originais.
    7. Geração da matriz de correlação.
    8. Geração do gráfico de impacto do clipping.

    A função centraliza o fluxo de preparação dos dados,
    permitindo sua execução independente ou sua utilização
    por outros módulos do trabalho.

    Retorno
    -------
    X_norm : pandas.DataFrame
        Conjunto de atributos normalizados para o intervalo
        [0, 1], utilizado nos algoritmos de agrupamento.

    y : pandas.Series
        Variável resposta original da base de dados.
    """
    df, X, y = carregar_dados()
    informacoes_dados(df, X, y)
    _, X_norm = preprocessamento(X)
    resumo = analisar_clipping(X)
    analise_exploratoria(X, y)
    histogramas(df)
    matriz_correlacao(df)
    grafico_clipping(resumo)
    return X_norm, y

if __name__ == '__main__':
    executar()