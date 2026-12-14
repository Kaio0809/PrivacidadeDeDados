import numpy as np

def inicializar_centroides(K, d, seed=None):

    """Inicializa K centroides aleatórios no domínio normalizado.

    As coordenadas são amostradas de uma distribuição uniforme
    no intervalo [0, 1], sem utilizar os registros da base.

    Parâmetros
    ----------
    K : int
        Número de centroides.
    d : int
        Número de atributos por centroide.
    seed : int ou None, opcional
        Semente do gerador de números aleatórios.

    Retorno
    -------
    numpy.ndarray
        Matriz de centroides iniciais com dimensões (K, d).
    """
    rng = np.random.default_rng(seed)

    return rng.uniform(
        low=0.0,
        high=1.0,
        size=(K, d)
    )


def distancias_quadraticas(X, centroides):

    """Calcula as distâncias euclidianas quadráticas entre os pontos
    e todos os centroides.

    Utiliza a identidade ||x - c||² = ||x||² + ||c||² - 2<x, c>
    para realizar os cálculos de forma vetorizada. Pequenos valores
    negativos decorrentes de arredondamento são limitados a zero.

    Parâmetros
    ----------
    X : array-like
        Matriz de observações com dimensões (N, d).
    centroides : array-like
        Matriz de centroides com dimensões (K, d).

    Retorno
    -------
    numpy.ndarray
        Matriz (N, K) de distâncias euclidianas quadráticas.
    """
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

    """Atribui cada observação ao centroide mais próximo.

    A atribuição é realizada pela menor distância euclidiana
    quadrática entre a observação e os centroides disponíveis.

    Parâmetros
    ----------
    X : array-like
        Matriz de observações.
    centroides : array-like
        Matriz de centroides.

    Retorno
    -------
    rotulos : numpy.ndarray
        Índice do centroide atribuído a cada observação.
    distancias_minimas : numpy.ndarray
        Distância quadrática de cada observação ao seu centroide.
    """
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

    """Calcula as somas das coordenadas e as contagens por cluster.

    As somas e contagens são as estatísticas utilizadas na
    atualização dos centroides. Clusters vazios mantêm soma
    e contagem iguais a zero.

    Parâmetros
    ----------
    X : numpy.ndarray
        Matriz de observações com dimensões (N, d).
    rotulos : array-like
        Rótulos inteiros de 0 a K-1 atribuídos às observações.
    K : int
        Número de clusters.

    Retorno
    -------
    somas : numpy.ndarray
        Matriz (K, d) com as somas das coordenadas por cluster.
    contagens : numpy.ndarray
        Vetor de comprimento K com as quantidades de observações.
    """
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

    """Executa o treinamento do K-Means convencional pelo algoritmo
    de Lloyd, utilizado como referência nos experimentos.

    A cada iteração, atribui os pontos aos centroides mais próximos
    e atualiza os centroides pela média das observações de seus
    clusters. Se um cluster estiver vazio, mantém seu centroide
    anterior. O treinamento realiza exatamente T iterações.

    Parâmetros
    ----------
    dados : array-like
        Matriz de observações, preferencialmente normalizadas.
    K : int
        Número de clusters.
    T : int, opcional
        Número de iterações. Valor padrão: 20.
    seed : int ou None, opcional
        Semente utilizada na inicialização aleatória.
    centroides_iniciais : array-like ou None, opcional
        Matriz inicial (K, d). Quando fornecida, é copiada.

    Retorno
    -------
    centroides : numpy.ndarray
        Matriz com os centroides finais.
    rotulos : numpy.ndarray
        Rótulos atribuídos após a última atualização.

    Exceções
    --------
    ValueError
        Para dados vazios, não bidimensionais ou não finitos,
        K ou T menores que um, ou formato inicial incompatível.
    """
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

def calcular_orcamento(epsilon, T, d, alpha=0.5):

    """Distribui o orçamento de privacidade entre as iterações
    e as consultas de soma e contagem do DP-Lloyd.

    O orçamento por iteração é epsilon/T. A fração alpha é
    destinada às somas e a fração restante às contagens.

    Sob vizinhança por adição ou remoção de um registro no
    domínio [0, 1]^d, as sensibilidades L1 das somas e contagens
    são d e 1, respectivamente, com os centroides da iteração
    fixados. As escalas de Laplace são obtidas dividindo cada
    sensibilidade pelo orçamento de sua consulta.

    Parâmetros
    ----------
    epsilon : float
        Orçamento total de privacidade, positivo e finito.
    T : int
        Número de iterações.
    d : int
        Número de atributos.
    alpha : float, opcional
        Fração do orçamento destinada às somas.
        Deve pertencer a (0, 1). Valor padrão: 0,5.

    Retorno
    -------
    dict
        Orçamentos por iteração, soma e contagem, além das
        respectivas escalas do ruído de Laplace.

    Exceções
    --------
    ValueError
        Caso epsilon seja inválido, T ou d sejam menores que
        um, ou alpha esteja fora do intervalo permitido.
    """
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

    """Executa o algoritmo DP-Lloyd com o mecanismo de Laplace.

    Limita os atributos e centroides iniciais ao domínio [0, 1].
    A cada iteração, calcula somas e contagens dos clusters,
    adiciona ruídos de Laplace independentes e atualiza os
    centroides pela divisão das estatísticas perturbadas.

    Para contagens perturbadas menores ou iguais ao limiar,
    mantém os centroides anteriores, evitando divisões instáveis.
    Os novos centroides são projetados no intervalo [0, 1].

    A composição sequencial contabiliza as T iterações e as duas
    consultas de cada iteração. A garantia teórica de epsilon-DP
    da saída pressupõe inicialização independente dos dados
    privados, limites fixos, vizinhança por adição/remoção e
    aleatoriedade adequada não divulgada. Sementes fixas servem
    à reprodução dos experimentos públicos, não a uma publicação
    privada com aleatoriedade conhecida.

    Parâmetros
    ----------
    D : array-like
        Matriz de observações.
    K : int
        Número de clusters.
    T : int
        Número de iterações.
    epsilon : float
        Orçamento total de privacidade.
    alpha : float, opcional
        Fração do orçamento destinada às somas. Padrão: 0,5.
    limiar : float, opcional
        Contagem perturbada mínima para atualizar um centroide
        (a atualização exige valor estritamente superior).
        Valor padrão: 1,0.
    seed : int ou None, opcional
        Semente para inicialização e geração dos ruídos.
    centroides_iniciais : array-like ou None, opcional
        Matriz inicial (K, d). Quando fornecida, é copiada.

    Retorno
    -------
    numpy.ndarray
        Matriz (K, d) com os centroides finais perturbados.
        Os rótulos das observações e as estatísticas internas
        não são retornados.

    Exceções
    --------
    ValueError
        Caso os dados, os parâmetros, o limiar ou os centroides
        iniciais sejam inválidos.
    """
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

        # Sensibilidade L1 das somas: d; das contagens: 1 (adição/remoção).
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

    """Atribui novas observações aos centroides obtidos pelo DP-Lloyd.

    A previsão utiliza a menor distância quadrática, sem gerar
    novos ruídos. Os dados devem estar na mesma escala dos
    centroides. A função não protege automaticamente a
    divulgação de rótulos de registros privados.

    Parâmetros
    ----------
    D_novo : array-like
        Matriz de observações a serem agrupadas.
    centroides : array-like
        Matriz de centroides obtidos pelo DP-Lloyd.

    Retorno
    -------
    numpy.ndarray
        Rótulo do cluster atribuído a cada observação.
    """
    rotulos, _ = prever_kmeans(
        D_novo,
        centroides
    )

    return rotulos

def sse(X, centroides):

    """Calcula a soma dos quadrados dos erros (SSE) do agrupamento.

    A métrica soma as distâncias euclidianas quadráticas de cada
    observação ao centroide mais próximo, avaliando a compactação
    dos clusters em relação aos centroides fornecidos.

    Parâmetros
    ----------
    X : array-like
        Matriz de observações.
    centroides : array-like
        Matriz de centroides.

    Retorno
    -------
    float
        Soma das distâncias quadráticas mínimas.
    """
    _, distancias = prever_kmeans(
        X,
        centroides
    )

    return float(np.sum(distancias))


def combinacao2(n):

    """Calcula o número de pares não ordenados de n elementos.

    Utiliza a expressão C(n, 2) = n * (n - 1) / 2, de forma
    vetorizada, como etapa do cálculo do Adjusted Rand Index.

    Parâmetros
    ----------
    n : int ou array-like
        Quantidade ou conjunto de quantidades de elementos.

    Retorno
    -------
    numpy.float64 ou numpy.ndarray
        Número de pares para cada quantidade fornecida.
    """
    n = np.asarray(n, dtype=np.float64)

    return n * (n - 1) / 2


def tabela_contingencia(rotulos_a, rotulos_b):

    """Constrói uma tabela de contingência entre duas partições.

    Cada célula contém a quantidade de observações atribuídas
    simultaneamente a um cluster da primeira partição e a um
    cluster da segunda. Os rótulos são recodificados em índices
    consecutivos antes da contagem.

    Parâmetros
    ----------
    rotulos_a : array-like
        Rótulos da primeira partição.
    rotulos_b : array-like
        Rótulos da segunda partição, na mesma ordem de observações.

    Retorno
    -------
    numpy.ndarray
        Matriz de frequências conjuntas entre os clusters.

    Exceções
    --------
    ValueError
        Caso as partições tenham quantidades diferentes de rótulos.
    """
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

    """Calcula o Adjusted Rand Index (ARI) entre duas partições.

    A partir da tabela de contingência, calcula o número de
    pares concordantes e corrige a concordância esperada ao
    acaso. A correspondência independe da numeração dos clusters.

    ARI igual a 1 indica partições idênticas, valores próximos
    de zero indicam concordância próxima à esperada ao acaso e
    valores negativos indicam concordância inferior à esperada.

    Casos com menos de duas observações ou denominador igual
    a zero retornam 1,0.

    Parâmetros
    ----------
    rotulos_a : array-like
        Rótulos da primeira partição.
    rotulos_b : array-like
        Rótulos da segunda partição das mesmas observações.

    Retorno
    -------
    float
        Valor do Adjusted Rand Index.
    """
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

    """Calcula a variação percentual da SSE em relação ao K-Means
    convencional, utilizado como referência.

    Utiliza a expressão:
        100 * (sse_privado - sse_base) / sse_base

    Valores positivos indicam aumento da SSE; valores negativos
    indicam redução. Caso a SSE de referência seja zero, retorna
    NaN para evitar divisão por zero.

    Parâmetros
    ----------
    sse_base : float
        SSE do agrupamento convencional.
    sse_privado : float
        SSE do agrupamento obtido pelo DP-Lloyd.

    Retorno
    -------
    float
        Variação percentual da SSE ou NaN quando a base é zero.
    """
    if sse_base == 0:
        return np.nan

    return (
        (sse_privado - sse_base) /
        sse_base
    ) * 100


def avaliar(X, centroides_base, centroides_dp):

    """Compara a utilidade dos agrupamentos convencional e privado.

    Atribui as observações aos respectivos centroides e calcula
    a SSE de cada agrupamento, o aumento percentual da SSE, o
    ARI e a quantidade de clusters ativos (com observações).

    As métricas são calculadas sobre os dados originais de
    avaliação, não sendo automaticamente diferencialmente privadas.

    Parâmetros
    ----------
    X : array-like
        Matriz de observações utilizada na avaliação.
    centroides_base : array-like
        Centroides do K-Means convencional.
    centroides_dp : array-like
        Centroides obtidos pelo DP-Lloyd.

    Retorno
    -------
    dict
        Métricas de SSE convencional e privada, aumento da SSE,
        ARI e número de clusters ativos em ambos os agrupamentos.
    """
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

def teste_ari():

    """Verifica a implementação do Adjusted Rand Index.

    Testa partições idênticas com rótulos permutados, cujo ARI
    deve ser igual a 1, e partições cruzadas de quatro elementos,
    cujo ARI deve ser igual a -0,5.

    Retorno
    -------
    None

    Exceções
    --------
    AssertionError
        Caso algum resultado seja diferente do valor esperado.
    """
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

    """Verifica o cálculo da SSE em um exemplo simples.

    Utiliza duas observações e um centroide na origem, para os
    quais a soma das distâncias quadráticas é igual a 1.

    Retorno
    -------
    None

    Exceções
    --------
    AssertionError
        Caso a SSE calculada seja diferente de 1,0.
    """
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

    """Verifica a sensibilidade das somas e contagens em um exemplo
    de bases vizinhas, utilizando centroides fixos.

    Adiciona um registro com duas coordenadas iguais a um a
    uma base bidimensional normalizada e verifica se a contagem
    total varia em uma unidade e a norma L1 das somas varia em
    duas unidades. O teste ilustra os limites teóricos para
    essa dimensão, sem constituir uma demonstração geral.

    Retorno
    -------
    None

    Exceções
    --------
    AssertionError
        Caso as alterações não correspondam aos valores esperados.
    """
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

    """Verifica a contabilização do orçamento de privacidade.

    Para diferentes valores de alpha, calcula a soma dos
    orçamentos de soma e contagem ao longo de T iterações e
    confere se o total corresponde ao epsilon especificado.

    Retorno
    -------
    None

    Exceções
    --------
    AssertionError
        Caso a soma dos orçamentos seja diferente de epsilon.
    """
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

    """Verifica as propriedades numéricas dos centroides do DP-Lloyd.

    Utiliza dados sintéticos e epsilon pequeno para testar uma
    situação com alta intensidade de ruído. Confere as dimensões
    dos centroides, a ausência de valores não finitos e a
    permanência no intervalo [0, 1].

    Retorno
    -------
    None

    Exceções
    --------
    AssertionError
        Caso alguma propriedade numérica esperada não seja satisfeita.
    """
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

    """Verifica o comportamento do DP-Lloyd quando há clusters vazios.

    Utiliza observações idênticas e dez clusters para criar uma
    situação degenerada. Confere se o algoritmo produz centroides
    finitos e mantém a dimensão esperada, mesmo nessa situação.

    Retorno
    -------
    None

    Exceções
    --------
    AssertionError
        Caso os centroides sejam não finitos ou tenham dimensão
        diferente da esperada.
    """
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

    """Verifica a aproximação do DP-Lloyd ao K-Means convencional
    quando a intensidade do ruído é baixa.

    Gera dois grupos sintéticos, utiliza os mesmos centroides
    iniciais para ambos os algoritmos e executa o DP-Lloyd com
    epsilon elevado. Compara os centroides finais utilizando
    tolerância absoluta de 1e-4 (além da tolerância relativa
    padrão de numpy.allclose).

    Retorno
    -------
    None

    Exceções
    --------
    AssertionError
        Caso os centroides finais não sejam suficientemente próximos.
    """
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


def testar():

    """Executa todos os testes de verificação do módulo.

    Verifica o ARI, a SSE, a sensibilidade em um exemplo, a
    contabilização do orçamento, a estabilidade numérica do
    DP-Lloyd, o tratamento de clusters vazios e a aproximação
    ao K-Means convencional quando o ruído é baixo.

    Exibe uma mensagem de confirmação caso todos os testes
    sejam concluídos. Esses testes verificam propriedades da
    implementação, mas não substituem uma prova de privacidade
    diferencial.

    Retorno
    -------
    None
    """
    teste_ari()
    teste_sse()
    teste_sensibilidade()
    teste_orcamento()
    teste_dp()
    teste_clusters_vazios()
    teste_ruido_baixo()

    print('\nTodos os testes passaram.')





if __name__ == '__main__':
    testar()
