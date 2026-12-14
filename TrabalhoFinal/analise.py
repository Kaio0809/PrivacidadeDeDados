import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

CHAVES = ['epsilon', 'K', 'T', 'alpha']
METRICAS = ['ari', 'sse_baseline', 'sse_privado', 'aumento_sse',
            'clusters_ativos_baseline', 'clusters_ativos_privado']
ARI_MINIMO = 0.8
SSE_MAXIMO = 10


def resumir(df):
    """
    Calcula as estatísticas descritivas das métricas para cada
    combinação de hiperparâmetros avaliada.

    Os resultados são agrupados por epsilon, K, T e alpha.
    Para cada métrica, são calculados a média, o desvio-padrão,
    a mediana e o número de observações.

    Uma execução é considerada bem-sucedida quando apresenta,
    simultaneamente, ARI maior ou igual a 0,8 e aumento da
    SSE menor ou igual a 10%.

    Parâmetros
    ----------
    df : pandas.DataFrame
        Resultados individuais das execuções experimentais.

    Retorno
    -------
    pandas.DataFrame
        Tabela com as estatísticas descritivas e a taxa de
        sucesso de cada configuração de hiperparâmetros.
    """
    df = df.copy()
    df['sucesso'] = (df.ari >= ARI_MINIMO) & (df.aumento_sse <= SSE_MAXIMO)
    resumo = df.groupby(CHAVES)[METRICAS].agg(['mean', 'std', 'median', 'count'])
    resumo.columns = ['_'.join(c) for c in resumo.columns]
    resumo = resumo.join(df.groupby(CHAVES).sucesso.mean().rename('taxa_sucesso'))
    return resumo.reset_index()


def ranking(resumo):
    """
    Classifica as configurações de hiperparâmetros de acordo
    com o orçamento de privacidade e a qualidade dos resultados.

    Uma configuração é considerada aceitável quando o ARI
    médio é maior ou igual a 0,8 e o aumento médio da SSE
    é menor ou igual a 10%.

    A função de perda combina a discordância entre os
    agrupamentos e o aumento relativo da SSE, atribuindo
    pesos iguais às duas métricas normalizadas.

    Valores negativos de aumento da SSE são considerados
    iguais a zero no cálculo da perda, evitando que uma
    redução da SSE compense uma baixa concordância.

    As configurações são ordenadas pelo menor epsilon,
    priorizando as aceitáveis e, em seguida, aquelas com
    menor perda. K, T e alpha são utilizados como critérios
    adicionais de desempate.

    Parâmetros
    ----------
    resumo : pandas.DataFrame
        Tabela com as estatísticas descritivas de cada
        configuração, obtida pela função resumir.

    Retorno
    -------
    pandas.DataFrame
        Tabela ordenada contendo os resultados, a indicação
        de aceitabilidade e o valor da função de perda.
    """
    r = resumo.copy()
    r['aceitavel'] = (r.ari_mean >= ARI_MINIMO) & (r.aumento_sse_mean <= SSE_MAXIMO)
    r['perda'] = 0.5 * ((1-r.ari_mean)/(1-ARI_MINIMO) +
                         r.aumento_sse_mean.clip(lower=0)/SSE_MAXIMO)
    return r.sort_values(['epsilon', 'aceitavel', 'perda', 'K', 'T', 'alpha'],
                         ascending=[True, False, True, True, True, True])


def salvar(fig, pasta, nome):
    """
    Salva uma figura Matplotlib em formato PNG com resolução
    de 180 DPI.

    Ajusta automaticamente o espaçamento dos elementos da
    figura e, após o salvamento, fecha a figura para liberar
    os recursos utilizados.

    Parâmetros
    ----------
    fig : matplotlib.figure.Figure
        Figura que será salva.

    pasta : pathlib.Path
        Diretório de destino da imagem.

    nome : str
        Nome do arquivo, sem a extensão.

    Retorno
    -------
    None
    """
    fig.tight_layout()
    fig.savefig(pasta / (nome + '.png'), dpi=180)
    plt.close(fig)


def graficos(r, pasta):
    """
    Gera os gráficos referentes aos quatro experimentos
    de avaliação individual dos hiperparâmetros.

    Os gráficos apresentam a média das métricas e barras
    de erro correspondentes ao desvio-padrão das repetições.

    Experimentos
    ------------
    E1 : Impacto do orçamento de privacidade (epsilon).
        Mantém K=5, T=25 e alpha=0,5 fixos.
        Avalia o ARI, a SSE privada e o aumento percentual
        da SSE em função de epsilon, utilizando escala
        logarítmica no eixo horizontal.

    E2 : Impacto do número de iterações (T).
        Mantém K=5 e alpha=0,5 fixos.
        Compara o ARI e o aumento da SSE para diferentes
        números de iterações.

    E3 : Impacto do número de clusters (K).
        Mantém T=25 e alpha=0,5 fixos.
        Compara o ARI e o aumento da SSE para diferentes
        quantidades de clusters.

    E4 : Impacto da distribuição do orçamento (alpha).
        Mantém K=5 e T=25 fixos.
        Avalia a influência da proporção do orçamento
        destinada às somas sobre as métricas de utilidade.

    Nos experimentos E2, E3 e E4, são considerados os valores
    de epsilon iguais a 1, 5 e 10.

    Os gráficos do experimento E1 incluem os limiares de
    utilidade ou a SSE do algoritmo convencional, conforme
    a métrica representada.

    Parâmetros
    ----------
    r : pandas.DataFrame
        Resultados agregados das configurações avaliadas.

    pasta : pathlib.Path
        Diretório onde os gráficos serão armazenados.

    Retorno
    -------
    None
        Os gráficos são salvos diretamente no diretório
        especificado.
    """
    pasta.mkdir(exist_ok=True)
    e1 = r.query('K == 5 and T == 25 and alpha == 0.5').sort_values('epsilon')
    for m, titulo, limiar in [('ari','ARI',0.8), ('aumento_sse','Aumento da SSE (%)',10),
                              ('sse_privado','SSE',None)]:
        fig, ax = plt.subplots(figsize=(8,5))
        ax.errorbar(e1.epsilon, e1[m+'_mean'], yerr=e1[m+'_std'].fillna(0),
                    marker='o', capsize=4, label='DP-Lloyd')
        if m == 'sse_privado':
            ax.plot(e1.epsilon,e1.sse_baseline_mean,'k--',label='Baseline')
        if limiar is not None:
            ax.axhline(limiar, color='green', linestyle=':', label='Limiar')
        ax.set(xscale='log', xlabel='Epsilon', ylabel=titulo,
               title='E1 — '+titulo+' (média ± DP)')
        ax.set_xticks(e1.epsilon, labels=[str(x) for x in e1.epsilon])
        ax.legend()
        salvar(fig,pasta,'E1_'+m)
    for nome, param, filtro in [
        ('E2','T','K == 5 and alpha == 0.5'),
        ('E3','K','T == 25 and alpha == 0.5'),
        ('E4','alpha','K == 5 and T == 25')]:
        sub = r.query(filtro)
        sub = sub[sub.epsilon.isin([1,5,10])]
        for m, ylabel in [('ari','ARI'),('aumento_sse','Aumento da SSE (%)')]:
            fig,ax = plt.subplots(figsize=(8,5))
            for e,g in sub.groupby('epsilon'):
                g=g.sort_values(param)
                ax.errorbar(g[param],g[m+'_mean'],yerr=g[m+'_std'].fillna(0),
                            marker='o',capsize=3,label=f'ε={e:g}')
            ax.set(xlabel=param,ylabel=ylabel,title=f'{nome} — média ± DP')
            ax.legend()
            salvar(fig,pasta,nome+'_'+m)


def analisar(df, pasta, somente_ranking=False):
    """
    Realiza a análise dos resultados experimentais do DP-Lloyd.

    Inicialmente, agrega as métricas das repetições de cada
    configuração de hiperparâmetros e aplica os critérios
    de classificação definidos na função ranking.

    Em seguida, seleciona a melhor configuração para cada
    valor de epsilon, priorizando aquelas que atendem aos
    limiares médios de utilidade e, posteriormente, aquelas
    que possuem menor valor da função de perda.

    Identifica também o menor epsilon cuja configuração
    selecionada apresenta ARI médio maior ou igual a 0,8
    e aumento médio da SSE menor ou igual a 10%.

    Quando somente_ranking é False, são geradas as tabelas
    e os gráficos dos experimentos E1, E2, E3 e E4, além
    de um gráfico de dispersão das configurações avaliadas,
    relacionando o ARI médio e o aumento médio da SSE.

    No gráfico de dispersão, as cores representam o
    logaritmo de epsilon, as marcações em X identificam
    as configurações selecionadas e as linhas pontilhadas
    delimitam os critérios de utilidade.

    Parâmetros
    ----------
    df : pandas.DataFrame
        Tabela com os resultados individuais das execuções
        experimentais.

    pasta : pathlib.Path
        Diretório de destino dos arquivos, tabelas e gráficos.
        O diretório deve existir antes da chamada da função.

    somente_ranking : bool, opcional
        Quando True, realiza apenas a agregação, classificação,
        seleção das melhores configurações e geração do
        relatório textual.

        Quando False, também realiza a análise individual
        dos experimentos e gera os gráficos.

        Valor padrão: False.

    Arquivos gerados
    ----------------
    resumo.csv
        Estatísticas descritivas, critérios de aceitabilidade
        e função de perda de todas as configurações.

    melhores_por_epsilon.csv
        Melhor configuração selecionada para cada orçamento
        de privacidade avaliado.

    interpretacao.txt
        Relatório textual com os resultados agregados e a
        identificação do menor epsilon aceitável.

    graficos/
        Diretório contendo as visualizações dos experimentos
        e do Grid Search, gerado quando somente_ranking
        é False.

    Retorno
    -------
    pandas.DataFrame
        Tabela contendo a melhor configuração selecionada
        para cada valor de epsilon.
    """
    r = ranking(resumir(df))
    r.to_csv(pasta/'resumo.csv',index=False)
    melhores = r.groupby('epsilon',sort=True).head(1)
    melhores.to_csv(pasta/'melhores_por_epsilon.csv',index=False)
    campos = CHAVES + ['ari_mean','ari_std','aumento_sse_mean','aumento_sse_std',
                      'sse_privado_mean','clusters_ativos_privado_mean','taxa_sucesso','aceitavel','perda']
    linhas = ['Comparação por orçamento (média, desvio-padrão e taxa de sucesso)', '',
              melhores[campos].round(4).to_string(index=False)]
    aceitos = melhores[melhores.aceitavel]
    if aceitos.empty:
        linhas.append('\nNenhuma configuração selecionada atingiu ambos os limiares médios.')
    else:
        x = aceitos.iloc[0]
        linhas.append(
            f'\nMenor epsilon aceitável: {x["epsilon"]:g}; '
            f'K={x["K"]:g}, '
            f'T={x["T"]:g}, '
            f'alpha={x["alpha"]:g}.'
        )
    if not somente_ranking:
        e1 = r.query('K == 5 and T == 25 and alpha == 0.5')
        linhas += ['\nE1 — configuração fixa', e1[campos].round(4).to_string(index=False)]
        for nome,param,filtro in [('E2','T','K == 5 and alpha == 0.5'),
                                   ('E3','K','T == 25 and alpha == 0.5'),
                                   ('E4','alpha','K == 5 and T == 25')]:
            sub=r.query(filtro)
            sub=sub[sub.epsilon.isin([1,5,10])]
            linhas += ['\n'+nome+' — variação de '+param,
                       sub.sort_values(['epsilon',param])[campos].round(4).to_string(index=False)]
        graficos(r,pasta/'graficos')
        fig, ax = plt.subplots(figsize=(8,5))
        ax.scatter(r.aumento_sse_mean,r.ari_mean,c=np.log10(r.epsilon),alpha=.35)
        ax.scatter(melhores.aumento_sse_mean,melhores.ari_mean,marker='x',c='black',label='Selecionados')
        ax.set(xlabel='Aumento médio da SSE (%)',ylabel='ARI médio',title='Configurações avaliadas')
        ax.axhline(.8,ls=':'); ax.axvline(10,ls=':'); ax.legend()
        salvar(fig,pasta/'graficos','grid')
    texto='\n'.join(linhas)
    (pasta/'interpretacao.txt').write_text(texto,encoding='utf-8')
    print(texto)
    return melhores