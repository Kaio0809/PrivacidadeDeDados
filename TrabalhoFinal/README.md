# APP1 — K-Means com Privacidade Diferencial (DP-Lloyd)

**Aluno:** Kaio Edmar Castro Barrêto  
**Matrícula:** 557246  
**Disciplina:** Privacidade de Dados — 2026.2  
**Professor:** Javam Machado — Universidade Federal do Ceará (UFC)

## 1. Objetivo

O trabalho implementa o algoritmo de Lloyd (K-Means) convencional e uma versão diferencialmente privada, DP-Lloyd, utilizando o mecanismo de Laplace. O objetivo é avaliar quanto a qualidade do agrupamento se altera com a introdução de ruído e identificar o menor orçamento de privacidade que atende aos critérios de utilidade adotados no estudo.

## 2. Instalação e execução

É recomendado Python 3.11–3.13. Abra o terminal na pasta que contém `main.py` e `requirements.txt`.

```bash
python -m venv .venv
```

Ative o ambiente no Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

No Linux/macOS:

```bash
source .venv/bin/activate
```

Instale as dependências e execute:

```bash
python -m pip install -r requirements.txt
python main.py
```

Na primeira execução, o programa tenta baixar o California Housing por meio de `sklearn.datasets.fetch_california_housing`. É necessário acesso à internet para a obtenção inicial. Alternativamente, coloque o CSV original em `datasets/california_housing.csv`, com os oito atributos listados abaixo e a coluna `MedHouseVal`.

### Outros comandos

| Comando | Finalidade |
|---|---|
| `python kmeans.py` | Executa os testes do algoritmo. |
| `python main.py --rapido` | Executa uma versão piloto (duas repetições). |
| `python main.py --sem-grid` | Executa somente as configurações necessárias aos experimentos E1–E4. |
| `python main.py --pular-dados` | Reutiliza `datasets/X_Normalizado.csv`, previamente gerado com os mesmos limites. |
| `python main.py --somente-graficos` | Regera o resumo e os gráficos da busca completa, a partir do CSV existente. |

A execução completa pode demorar. O programa salva o progresso após cada configuração; se interrompido, execute novamente o mesmo comando, sem alterar o código, os dados ou os parâmetros. Se aparecer a mensagem **Checkpoint incompatível**, renomeie ou mova a pasta de resultados correspondente antes de executar novamente. Isso preserva os experimentos anteriores e evita misturar configurações diferentes.

### Parâmetros da execução apresentada

Os resultados finais foram obtidos com `REPETICOES = 25`, semente de busca 42 e semente de confirmação 2027. Confira em `main.py` se o número de repetições está definido como 25. Confira também os limites em `dados.py`, conforme a tabela da seção 3. Se utilizar a versão inicial do pacote, que tinha 15 repetições e outros limites, ajuste essas constantes antes de reproduzir os resultados. Nessa versão inicial, caso apareça erro em `x.T` na análise, substitua a expressão por `x['T']` (a propriedade `T` de uma Series representa sua transposição).

## 3. Dataset e pré-processamento

A base California Housing (Scikit-learn/StatLib) contém 20.640 registros de grupos de blocos censitários da Califórnia, com dados do censo de 1990. São usados oito atributos numéricos. A variável `MedHouseVal` aparece na análise exploratória, mas não participa do agrupamento.

| Atributo | Descrição | Limites utilizados |
|---|---|---|
| MedInc | Renda mediana (dezenas de milhares de dólares) | 0 a 20 |
| HouseAge | Idade mediana dos imóveis (anos) | 0 a 60 |
| AveRooms | Média de cômodos por domicílio | 1 a 30 |
| AveBedrms | Média de dormitórios por domicílio | 0 a 15 |
| Population | População do grupo de blocos | 2 a 10.000 |
| AveOccup | Média de moradores por domicílio | 1 a 20 |
| Latitude | Latitude | 32 a 43 |
| Longitude | Longitude | −125 a −114 |

Primeiro se aplica clipping aos limites fixos e, depois, normalização min–max para [0,1]. Os limites são premissas públicas do experimento, não mínimos e máximos calculados a partir de uma base confidencial. Eles controlam a sensibilidade e evitam que atributos com escalas muito diferentes dominem as distâncias. O clipping alterou 26 valores de AveRooms, 23 de Population, 13 de AveOccup e 3 de AveBedrms (65 células de 165.120, cerca de 0,039%).

## 4. Modelagem de privacidade

A unidade de privacidade é um registro. Dois datasets são vizinhos quando diferem pela adição ou remoção de um registro. A garantia de ε-DP exige, para qualquer conjunto mensurável de saídas A,

```text
P[M(D) ∈ A] ≤ exp(ε) · P[M(D') ∈ A]
```

O K-Means atribui os pontos ao centroide mais próximo e atualiza os centroides pelas médias. No DP-Lloyd, cada iteração calcula as somas das coordenadas e as contagens dos grupos, perturba ambas com Laplace e atualiza os centroides utilizando somente essas estatísticas ruidosas.

Com os oito atributos normalizados, a sensibilidade L1 do vetor de somas é ΔS = 8 e a do vetor de contagens é ΔN = 1. Dado o histórico de centroides privados, cada registro pertence a apenas um cluster; por composição paralela entre clusters, não se multiplica a sensibilidade por K.

O orçamento total ε é dividido entre T iterações. O parâmetro α define a fração destinada às somas:

```text
ε_soma = α · ε / T
ε_contagem = (1 − α) · ε / T
b_soma = 8 / ε_soma
b_contagem = 1 / ε_contagem
```

O ruído tem média zero e distribuição Laplace de escala b. Os centroides são calculados pela razão das somas e contagens perturbadas, mantendo-se o centroide anterior se a contagem privada for menor ou igual a 1. A projeção do centroide em [0,1] é pós-processamento. A composição sequencial das T iterações totaliza ε. A inicialização deve ser independente dos dados.

A garantia formal vale para os centroides de uma execução aleatória do mecanismo, dadas essas premissas. A análise exploratória, o baseline, a SSE, o ARI e o grid search utilizam dados originais e não constituem, por si, uma publicação diferencialmente privada. As sementes fixas são utilizadas para reprodução acadêmica; em uma aplicação confidencial, seria necessário proteger a aleatoriedade, contabilizar múltiplas divulgações e tratar a seleção de parâmetros de forma privada.

## 5. Experimentos e métricas

| Experimento | Parâmetro variado |
|---|---|
| E1 | ε = 0,1; 0,5; 1; 5; 10; 50; 100 (K=5, T=25, α=0,5) |
| E2 | T = 5, 10, 25, 50 |
| E3 | K = 3, 5, 8, 10 |
| E4 | α = 0,25; 0,50; 0,75; 0,90 |
| E5 | Grid search: 7 × 4 × 4 × 4 = 448 configurações |

Nos experimentos E2–E4, ε assume 1, 5 e 10, mantendo-se os outros parâmetros nos valores de referência. Os resultados são fatias da mesma busca completa. Foram realizadas 11.200 execuções privadas na grade, mais 175 na confirmação (sete configurações × 25 novas sementes). O baseline utiliza a mesma inicialização e o mesmo número de iterações da versão privada correspondente.

- **SSE:** soma das distâncias euclidianas quadráticas aos centroides; quanto menor, mais compactos os grupos.
- **Aumento da SSE (%):** 100 × (SSE privada − SSE baseline) / SSE baseline. Mede a perda relativa; pode ser negativo quando a solução privada supera o baseline daquela execução.
- **ARI:** mede a concordância das duas partições, corrigida pelo acaso. O valor 1 indica partições idênticas; valores próximos de zero indicam concordância próxima à esperada ao acaso. Não é uma taxa de acerto.
- **Desvio-padrão:** quantifica a variabilidade entre repetições (não é intervalo de confiança).
- **Taxa de sucesso:** proporção de execuções com ARI ≥ 0,8 e aumento da SSE ≤ 10%.

O critério de utilidade média adotado foi ARI ≥ 0,8 e aumento da SSE ≤ 10%. Para cada ε, priorizam-se as configurações que atendem aos dois limiares e, em seguida, minimiza-se a perda conjunta:

```text
perda = 0,5 × [(1 − ARI médio)/0,2 + max(0, aumento médio da SSE)/10]
```

## 6. Principais resultados

O aumento de ε tende a melhorar a concordância e reduzir a SSE relativa, mas enfraquece a garantia de privacidade. Com orçamento fixo, aumentar T degradou a utilidade; aumentar K elevou a perda relativa da SSE nos recortes testados; aumentar α melhorou os resultados dos experimentos E4.

Na configuração padrão (E1), somente ε=100 atendeu aos dois critérios médios. Na busca, ε=5 chegou a ARI médio de 0,8177 e aumento médio da SSE de 4,1380%, mas não manteve o limiar de ARI na confirmação (0,7704).

A menor opção aceitável entre as configurações confirmadas foi:

| Parâmetro / métrica | Resultado |
|---|---:|
| ε | 10 |
| K | 3 |
| T | 5 |
| α | 0,75 |
| ARI médio ± DP | 0,8706 ± 0,2367 |
| Aumento médio da SSE ± DP | 4,8223% ± 12,6928 p.p. |
| Taxa de sucesso | 80% (20/25) |

Esse é um compromisso de utilidade observado na grade e na base analisada, não uma garantia universal de melhor agrupamento ou de privacidade forte. ε=100 serve como referência de alta utilidade, com proteção formal muito fraca.

## 7. Organização do projeto

| Arquivo | Função |
|---|---|
| `main.py` | Controla o pipeline, a grade de hiperparâmetros, as repetições e a confirmação. |
| `dados.py` | Obtém a base, gera a análise exploratória, aplica clipping e normalização. |
| `kmeans.py` | Implementa Lloyd, DP-Lloyd, cálculo de orçamento, métricas e testes. |
| `analise.py` | Consolida as métricas, ordena configurações e gera gráficos. |
| `requirements.txt` | Dependências e versões do ambiente. |

Os resultados da execução completa são gravados em `resultados/final/`: `execucoes.csv`, `resumo.csv`, `melhores_por_epsilon.csv`, `interpretacao.txt` e `graficos/`. A confirmação fica em `resultados/final/confirmacao/`. A análise exploratória é armazenada em `graficos/exploratoria/`, e `resultados/clipping.csv` registra o impacto dos limites.

## Referências

- Dwork, C.; Roth, A. *The Algorithmic Foundations of Differential Privacy*. 2014.
- Su, D. et al. *Differentially Private K-Means Clustering*. 2016.
- Scikit-learn. California Housing dataset (`fetch_california_housing`).