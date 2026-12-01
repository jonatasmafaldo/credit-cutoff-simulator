"""Funções puras para simular cutoffs de uma política de crédito.

Convenções: score alto = bom; target 1 = mau; aprova se ``score >= cutoff``.
Nada aqui faz IO nem depende de Streamlit, o que torna tudo fácil de testar.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

ArrayLike = Sequence[float] | np.ndarray | pd.Series

DEFAULT_CUTOFFS = np.arange(0, 1001, 10)


def _split(scores: ArrayLike, target: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Separa os scores de bons e maus, validando que existem as duas classes."""
    scores = np.asarray(scores, dtype=float)
    target = np.asarray(target).astype(int)
    if scores.shape != target.shape:
        raise ValueError("scores e target precisam ter o mesmo tamanho")
    good, bad = scores[target == 0], scores[target == 1]
    if len(good) == 0 or len(bad) == 0:
        raise ValueError("É preciso ter bons e maus para calcular a métrica")
    return good, bad


def auc(scores: ArrayLike, target: ArrayLike) -> float:
    """Probabilidade de um bom aleatório ter score maior que um mau aleatório.

    Empates contam meio ponto. Cálculo pela soma de ranks (Mann-Whitney U):
    ranqueia todos os scores juntos; se o modelo separa bem, os bons ficam
    com os ranks altos. ``U = soma_ranks_bons - n_bons*(n_bons+1)/2`` conta
    quantos pares (bom, mau) o bom vence; dividir por ``n_bons*n_maus`` dá a AUC.
    """
    good, bad = _split(scores, target)
    ranks = pd.Series(np.concatenate([good, bad])).rank(method="average").to_numpy()
    n_good, n_bad = len(good), len(bad)
    u = ranks[:n_good].sum() - n_good * (n_good + 1) / 2
    return float(u / (n_good * n_bad))


def ks(scores: ArrayLike, target: ArrayLike) -> float:
    """Kolmogorov-Smirnov: maior distância entre as acumuladas de score de maus e bons.

    Para cada score ``c``, ``F_maus(c)`` é a fração dos maus com score <= c (o quanto
    dos maus eu já "cortei" se reprovar até c) e ``F_bons(c)`` o mesmo para os bons.
    KS = max_c |F_maus(c) - F_bons(c)|: o ponto em que o corte separa melhor as classes.
    """
    good, bad = _split(scores, target)
    grid = np.unique(np.concatenate([good, bad]))
    cdf_good = np.searchsorted(np.sort(good), grid, side="right") / len(good)
    cdf_bad = np.searchsorted(np.sort(bad), grid, side="right") / len(bad)
    return float(np.max(np.abs(cdf_bad - cdf_good)))


def cutoff_table(
    scores: ArrayLike, target: ArrayLike, cutoffs: ArrayLike | None = None
) -> pd.DataFrame:
    """Métricas da carteira aprovada para cada cutoff.

    Colunas: cutoff, n_approved, n_good, n_bad, approval_rate, bad_rate
    (bad rate dos aprovados; NaN quando ninguém é aprovado).
    """
    scores = np.asarray(scores, dtype=float)
    target = np.asarray(target).astype(int)
    cutoffs = np.asarray(DEFAULT_CUTOFFS if cutoffs is None else cutoffs)

    def n_at_or_above(values: np.ndarray) -> np.ndarray:
        # searchsorted 'left' = quantos ficam abaixo do cutoff; o resto é aprovado
        return len(values) - np.searchsorted(np.sort(values), cutoffs, side="left")

    n_approved = n_at_or_above(scores)
    n_bad = n_at_or_above(scores[target == 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        bad_rate = np.where(n_approved > 0, n_bad / n_approved, np.nan)

    return pd.DataFrame(
        {
            "cutoff": cutoffs,
            "n_approved": n_approved,
            "n_good": n_approved - n_bad,
            "n_bad": n_bad,
            "approval_rate": n_approved / len(scores),
            "bad_rate": bad_rate,
        }
    )


def expected_profit(table: pd.DataFrame, ticket: float, margin: float, lgd: float) -> pd.Series:
    """Resultado esperado (R$) por cutoff.

    Cada bom aprovado rende ``ticket * margin``; cada mau aprovado perde ``ticket * lgd``.
    """
    return table["n_good"] * ticket * margin - table["n_bad"] * ticket * lgd


def optimal_cutoff(table: pd.DataFrame, ticket: float, margin: float, lgd: float) -> pd.Series:
    """Linha da tabela com maior resultado esperado (empate: o menor cutoff, que aprova mais)."""
    profit = expected_profit(table, ticket, margin, lgd)
    ordered = table.assign(expected_profit=profit).sort_values("cutoff", kind="stable")
    return ordered.loc[ordered["expected_profit"].idxmax()]
