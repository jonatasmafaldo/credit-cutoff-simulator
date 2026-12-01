"""Simulador de cutoff de política de crédito (Streamlit).

Rodar: uv run streamlit run app/main.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]

# O Streamlit roda este script de novo a cada interação, mas no mesmo processo Python,
# onde módulos já importados ficam em cache (sys.modules). Ele só descarta módulos
# alterados para sessões que estavam abertas no momento da mudança. No Streamlit Cloud,
# um deploy atualiza os arquivos sem reiniciar o processo, então uma sessão nova
# importaria a versão antiga de `cutoff`. Descartar e reimportar custa milissegundos.
for _name in [n for n in sys.modules if n == "cutoff" or n.startswith("cutoff.")]:
    del sys.modules[_name]

try:
    import cutoff  # noqa: F401
except ImportError:  # ambiente que não instalou o pacote (ex.: deploy sem `uv sync`)
    sys.path.insert(0, str(ROOT / "src"))

from cutoff.data import make_synthetic, standardize  # noqa: E402
from cutoff.formatting import brl, money_unit, num, pct  # noqa: E402
from cutoff.model import train_baseline  # noqa: E402
from cutoff.simulator import auc, cutoff_table, expected_profit, ks  # noqa: E402
from cutoff.versioning import source_fingerprint  # noqa: E402

SCORES_PATH = Path(os.environ.get("CUTOFF_SCORES_PATH", ROOT / "artifacts" / "scores.parquet"))
LINE = "#2a78d6"  # série (azul)
OPTIMAL = "#eb6834"  # destaque do ótimo (laranja)
SELECTED = "#898781"  # cutoff escolhido (cinza)


# --- dados ---------------------------------------------------------------------
@st.cache_data(show_spinner="Gerando base sintética e treinando o modelo...")
def synthetic_scores(code_version: str) -> pd.DataFrame:
    """Treina no sintético. ``code_version`` só entra na chave do cache.

    O ``st.cache_data`` só percebe mudanças no código desta função, não em
    ``model.py``/``features.py``. Sem o hash do pacote como argumento, um deploy que
    muda o modelo continuaria servindo os scores do modelo antigo.
    """
    return train_baseline(standardize(make_synthetic())).test_scores


def load_scores() -> tuple[pd.DataFrame, str]:
    # sem cache: ler o parquet leva milissegundos, e um cache aqui ficaria velho
    # quando o modelo fosse retreinado
    if SCORES_PATH.exists():
        return pd.read_parquet(SCORES_PATH), f"`{SCORES_PATH.name}`"
    return synthetic_scores(source_fingerprint()), "base sintética gerada na hora (seed 42)"


# --- layout --------------------------------------------------------------------
st.set_page_config(page_title="Simulador de cutoff", page_icon="📊", layout="wide")
st.title("Simulador de cutoff de crédito")

scores, source = load_scores()

with st.sidebar:
    st.header("Premissas financeiras")
    ticket = st.number_input("Ticket médio (R$)", min_value=0.0, value=5_000.0, step=500.0)
    margin = st.number_input(
        "Margem por bom pagador (% do ticket)", min_value=0.0, value=15.0, step=1.0
    )
    lgd = st.number_input("LGD — perda por mau pagador (% do ticket)", 0.0, 100.0, 70.0, 5.0)
    margin, lgd = margin / 100, lgd / 100
    st.caption(
        f"Cada bom aprovado rende **{brl(ticket * margin)}**; "
        f"cada mau aprovado custa **{brl(ticket * lgd)}**."
    )
    st.divider()
    st.header("Qualidade do modelo")
    q = st.columns(2)
    q[0].metric("AUC", f"{auc(scores['score'], scores['target']):.3f}".replace(".", ","))
    q[1].metric("KS", f"{ks(scores['score'], scores['target']):.3f}".replace(".", ","))
    st.caption("Medem a separação entre bons e maus; não dependem do cutoff.")
    st.divider()
    st.caption(f"Dados: {source} · {len(scores):,} propostas de teste".replace(",", "."))

table = cutoff_table(scores["score"], scores["target"])
table["expected_profit"] = expected_profit(table, ticket, margin, lgd)
best = table.loc[table["expected_profit"].idxmax()]  # tabela já ordenada: empate -> menor

if "cutoff" not in st.session_state:
    st.session_state.cutoff = int(best["cutoff"])

col_slider, col_button = st.columns([3, 1], vertical_alignment="bottom")
with col_slider:
    chosen = st.slider("Score de corte (aprova se score ≥ cutoff)", 0, 1000, step=10, key="cutoff")
with col_button:
    st.button(
        "Ir ao ótimo",
        on_click=lambda: st.session_state.update(cutoff=int(best["cutoff"])),
        width="stretch",
    )

row = table.loc[table["cutoff"] == chosen].iloc[0]
gap = row["expected_profit"] - best["expected_profit"]

m = st.columns(3)
m[0].metric("Taxa de aprovação", pct(row["approval_rate"]))
m[1].metric("Bad rate dos aprovados", pct(row["bad_rate"], 2))
# unidade no título (R$ mi, R$ mil...) para o valor caber no card em telas estreitas
div, unit = money_unit(best["expected_profit"])
m[2].metric(
    f"Resultado ({unit})",
    num(row["expected_profit"] / div),
    delta=None if gap == 0 else f"{num(gap / div)} vs. ótimo",
)

st.info(
    f"**Cutoff ótimo: {int(best['cutoff'])}** — resultado {brl(best['expected_profit'])}, "
    f"aprovação {pct(best['approval_rate'])}, bad rate {pct(best['bad_rate'], 2)}."
)

# --- gráfico: 3 painéis, mesmo eixo X (sem eixo duplo) --------------------------
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.07,
    subplot_titles=("Taxa de aprovação", "Bad rate dos aprovados", "Resultado esperado (R$)"),
)
panels = [
    ("approval_rate", "%{y:.1%}", ".0%"),
    ("bad_rate", "%{y:.2%}", ".0%"),
    ("expected_profit", "R$ %{y:,.0f}", "~s"),
]
for i, (col, hover, tickformat) in enumerate(panels, start=1):
    fig.add_trace(
        go.Scatter(
            x=table["cutoff"],
            y=table[col],
            mode="lines",
            line={"color": LINE, "width": 2},
            hovertemplate=f"cutoff %{{x}}<br>{hover}<extra></extra>",
            showlegend=False,
        ),
        row=i,
        col=1,
    )
    fig.update_yaxes(tickformat=tickformat, row=i, col=1)

fig.add_vline(x=chosen, line={"color": SELECTED, "width": 1.5, "dash": "dash"})
fig.add_vline(x=best["cutoff"], line={"color": OPTIMAL, "width": 2})
fig.add_annotation(
    x=best["cutoff"],
    y=1.0,
    yref="paper",
    text=f"ótimo {int(best['cutoff'])}",
    showarrow=False,
    xanchor="left",
    xshift=4,
    font={"color": OPTIMAL},
)
fig.add_annotation(
    x=chosen,
    y=0.0,
    yref="paper",
    text=f"escolhido {chosen}",
    showarrow=False,
    xanchor="left",
    xshift=4,
    yanchor="bottom",
)
# eixo X a partir do percentil 1% dos scores: abaixo disso as curvas são planas
x_min = min(chosen, int(scores["score"].quantile(0.01)) // 50 * 50)
fig.update_xaxes(range=[x_min, 1000])
fig.update_xaxes(title_text="Score de corte", row=3, col=1)
fig.update_layout(height=720, margin={"t": 40, "b": 40}, hovermode="x")
st.plotly_chart(fig, width="stretch")

with st.expander("Tabela por cutoff"):
    st.dataframe(
        table.rename(
            columns={
                "cutoff": "Cutoff",
                "n_approved": "Aprovados",
                "n_good": "Bons",
                "n_bad": "Maus",
                "approval_rate": "Aprovação",
                "bad_rate": "Bad rate",
                "expected_profit": "Resultado (R$)",
            }
        ),
        hide_index=True,
        width="stretch",
    )

with st.expander("Como ler as métricas"):
    st.markdown(
        """
- **Score**: `round((1 − PD) × 1000)` de uma regressão logística; quanto maior, menor o risco.
- **AUC**: probabilidade de um bom aleatório ter score maior que um mau aleatório
  (0,5 = moeda; 1 = separação perfeita). Não depende do cutoff.
- **KS**: maior distância entre a distribuição acumulada de score dos maus e a dos bons.
  Mede separação, **não** é o cutoff que maximiza o resultado.
- **Resultado esperado** = bons aprovados × ticket × margem − maus aprovados × ticket × LGD.
  O ótimo é o cutoff que maximiza esse valor (empate: o menor, que aprova mais).
"""
    )
