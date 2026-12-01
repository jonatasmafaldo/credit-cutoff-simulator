# CLAUDE.md — credit-cutoff-simulator

Simulador de cutoff de política de crédito: dado um score e o target (bom/mau),
calcula aprovação, bad rate dos aprovados, AUC, KS e resultado esperado em R$,
e sugere o cutoff que maximiza o resultado. App em Streamlit.

## Stack
- Python 3.11, gerenciado com **uv** (`pyproject.toml` + `uv.lock`)
- pandas, numpy, scikit-learn, pyarrow, streamlit, plotly
- Testes: pytest. Lint/format: ruff.
- CI: GitHub Actions (`.github/workflows/ci.yml`) roda ruff + pytest em push e PR.

## Comandos
```bash
uv sync                                   # instala deps (cria .venv)
uv run pytest                             # testes
uv run ruff check .                       # lint
uv run ruff format .                      # formata (CI usa --check)
uv run python scripts/make_synthetic.py   # gera data/synthetic.csv
uv run python scripts/train.py            # treina e salva artifacts/scores.parquet
uv run streamlit run app/main.py          # app local
```
Antes de commitar: `uv run ruff check . && uv run ruff format --check . && uv run pytest`.

## Estrutura
- `src/cutoff/` — pacote importável (`from cutoff.simulator import ...`)
  - `data.py` — loader do Give Me Some Credit e do sintético (mesmas colunas)
  - `features.py` — `GMSCCleaner`: trata outliers do GMSC (tetos aprendidos só no `fit`)
  - `model.py` — baseline: `GMSCCleaner` → imputação → padronização → logística
  - `simulator.py` — **funções puras** (sem IO, sem Streamlit) de métricas por cutoff
- `scripts/` — CLIs finas que chamam o pacote
- `app/main.py` — Streamlit; só orquestra e desenha, a lógica fica em `src/cutoff/`
- `tests/` — um arquivo por módulo
- `data/` e `artifacts/` — **fora do git**

## Convenções do domínio
- `target = 1` significa **mau** (como `SeriousDlqin2yrs` no GMSC).
- Score **alto = bom**, escala 0–1000: `score = round((1 - PD) * 1000)`.
- Aprova se `score >= cutoff`.
- Resultado esperado = `bons_aprovados * ticket * margem - maus_aprovados * ticket * LGD`.
- Cutoff ótimo = argmax do resultado; em empate, o menor cutoff (aprova mais).
- Seeds fixas (`random_state=42`) em tudo que é aleatório.
- Métricas do app usam só os scores do conjunto de **teste**.

## Armadilhas do Streamlit (não remover em `app/main.py`)
O Streamlit Cloud aplica deploy sem reiniciar o processo Python. Por isso:
- O app remove `cutoff.*` do `sys.modules` no início de cada execução; sem isso, uma
  sessão nova usa o módulo antigo em memória (`ImportError` depois do deploy).
- `synthetic_scores` recebe `source_fingerprint()` (hash de `src/cutoff/*.py`) como
  argumento: o `st.cache_data` só invalida quando muda o código da própria função, e
  serviria scores de um modelo antigo.

## Convenções de código e git
- Testes antes ou junto de cada função do simulador; casos pequenos calculados à mão.
- Type hints e docstrings curtas em funções públicas.
- Um entregável = uma branch (`feat/...`, `ci/...`, `docs/...`, `chore/...`) = um PR para `main`.
- Commits pequenos, mensagem no imperativo.
- Nunca commitar `data/`, CSVs reais ou `.env`.
