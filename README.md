# credit-cutoff-simulator

[![CI](https://github.com/jonatasmafaldo/credit-cutoff-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/jonatasmafaldo/credit-cutoff-simulator/actions/workflows/ci.yml)

Simulador de **cutoff de política de crédito**. Você ajusta o score de corte e vê,
na hora, a taxa de aprovação, o bad rate dos aprovados e o resultado esperado em R$.
O app também sugere o cutoff que maximiza o resultado.

**App publicado:** https://credit-cutoff-simulator.streamlit.app/

## O que o app mostra
- **Slider de cutoff** (aprova se `score ≥ cutoff`) e botão para voltar ao cutoff ótimo.
- **Métricas**: taxa de aprovação, bad rate dos aprovados, resultado esperado, AUC e KS.
- **Gráficos** de aprovação, bad rate e resultado ao longo dos cutoffs, com o ótimo destacado.
- **Premissas editáveis**: ticket médio, margem por bom pagador e LGD.

Resultado esperado = `bons aprovados × ticket × margem − maus aprovados × ticket × LGD`.

## Rodar localmente (dados sintéticos)
Pré-requisito: [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/make_synthetic.py   # data/synthetic.csv (seed 42, ~7% de maus)
uv run python scripts/train.py            # artifacts/scores.parquet
uv run streamlit run app/main.py
```
Sem `artifacts/scores.parquet`, o app gera o sintético e treina o modelo sozinho
(é o que acontece no Streamlit Cloud).

## Rodar com o dado real (Give Me Some Credit)
1. Baixe `cs-training.csv` da competição
   [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data) no Kaggle
   (precisa de conta e de aceitar as regras da competição).
2. Coloque em `data/cs-training.csv`. A pasta `data/` está no `.gitignore`, então
   o dado nunca vai para o repositório.
3. Treine e rode:
   ```bash
   uv run python scripts/train.py --data data/cs-training.csv
   uv run streamlit run app/main.py
   ```
O sintético usa os mesmos nomes de coluna do arquivo do Kaggle, então o mesmo
loader (`cutoff.data.load_gmsc`) lê os dois.

## Estrutura
```
src/cutoff/
  data.py        loader do GMSC + gerador sintético (mesmo schema)
  features.py    tratamento de outliers do GMSC (códigos 96/98, tetos no p99, log da renda)
  model.py       baseline: tratamento + imputação mediana + padronização + logística
  simulator.py   funções puras: AUC, KS, tabela por cutoff, resultado e ótimo
  formatting.py  R$ e % no padrão brasileiro
scripts/         make_synthetic.py, train.py
app/main.py      Streamlit
tests/           pytest (casos calculados à mão no simulador; AppTest no app)
```

## Decisões
- **Regressão logística como baseline**: é o padrão de scorecards. Os coeficientes são
  interpretáveis, a saída já é uma probabilidade e o modelo é fácil de auditar.
  Qualquer modelo mais complexo precisa provar que bate ela.
- **Tratamento das variáveis antes da logística** (`features.py`). O arquivo real tem
  códigos especiais 96/98 nos atrasos (bad rate ~55%), utilização do rotativo até 50 mil
  e DebtRatio até 330 mil. Num modelo linear, isso distorce os coeficientes. Os códigos
  viram missing com uma flag, utilização e DebtRatio são limitados no p99 **do treino**
  e a renda entra em log, com uma flag de missing. Resultado no dado real (teste):

  | | AUC | KS | Cutoff ótimo | Bad rate | Resultado* |
  |---|---|---|---|---|---|
  | Sem tratamento | 0,707 | 0,331 | 870 | 4,91% | R$ 22,9 mi |
  | Com tratamento | 0,851 | 0,543 | 850 | 3,62% | R$ 24,4 mi |

  \*Ticket de R$ 5.000, margem de 15%, LGD de 70%, 45 mil propostas de teste. A escolha
  foi feita por validação cruzada de 5 folds no treino (AUC 0,694 → 0,850); o teste foi
  medido uma única vez.
- **Score = round((1 − PD) × 1000)**: alto = bom.
- **Métricas só no conjunto de teste** (split 70/30 estratificado, seed 42), para não
  medir o modelo nos dados em que ele foi treinado.
- **AUC** via soma de ranks (Mann-Whitney) e **KS** como a máxima distância entre as
  acumuladas de maus e bons. Os dois são conferidos nos testes contra scikit-learn e scipy.
- **O cutoff ótimo usa os maus observados**, não a PD prevista. Por isso ele pode ficar
  diferente do ponto de equilíbrio teórico `PD = margem / (margem + LGD)` quando o modelo
  está descalibrado (no sintético, a logística superestima a PD entre os scores 780 e 840).

## Desenvolvimento
```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```
O CI (GitHub Actions) roda os mesmos comandos em cada push no `main` e em cada PR.

## Próximos passos possíveis
- Calibração (Platt/isotônica) e binning/WoE das variáveis.
- Comparar a logística com um gradient boosting.
- Cutoff por segmento e restrição de aprovação mínima.
