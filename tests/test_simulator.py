"""Testes do simulador com um caso pequeno calculado à mão.

Base: 6 clientes, score alto = bom, target 1 = mau.

    score : 100 200 300 400 500 600
    target:   1   1   0   1   0   0     -> bons = {300, 500, 600}, maus = {100, 200, 400}
"""

import numpy as np
import pytest
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from cutoff.simulator import auc, cutoff_table, expected_profit, ks, optimal_cutoff

SCORES = np.array([100, 200, 300, 400, 500, 600])
TARGET = np.array([1, 1, 0, 1, 0, 0])
CUTOFFS = [0, 250, 450, 700]


# --- AUC ---------------------------------------------------------------------
def test_auc_hand_case():
    # 9 pares (bom, mau). O bom ganha em 8: só perde o par (300, 400).
    assert auc(SCORES, TARGET) == pytest.approx(8 / 9)


def test_auc_ties_count_half():
    assert auc([5, 5], [1, 0]) == pytest.approx(0.5)


def test_auc_perfect_and_inverted():
    assert auc([1, 2, 3, 4], [1, 1, 0, 0]) == 1.0
    assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 0.0


def test_auc_matches_sklearn_on_random_data():
    rng = np.random.default_rng(0)
    target = rng.binomial(1, 0.1, 2_000)
    scores = rng.integers(0, 1001, 2_000) - 200 * target  # maus com score menor, com empates
    # sklearn mede P(score maior | classe positiva); aqui a classe "positiva" é o bom
    assert auc(scores, target) == pytest.approx(roc_auc_score(target == 0, scores))


# --- KS ----------------------------------------------------------------------
def test_ks_hand_case():
    # Acumuladas até c=200: maus 2/3, bons 0/3 -> distância 2/3 (máxima)
    assert ks(SCORES, TARGET) == pytest.approx(2 / 3)


def test_ks_zero_when_all_scores_equal():
    assert ks([7, 7, 7, 7], [1, 0, 1, 0]) == 0.0


def test_ks_matches_scipy_on_random_data():
    rng = np.random.default_rng(1)
    target = rng.binomial(1, 0.1, 2_000)
    scores = rng.integers(0, 1001, 2_000) - 200 * target
    expected = ks_2samp(scores[target == 0], scores[target == 1]).statistic
    assert ks(scores, target) == pytest.approx(expected)


@pytest.mark.parametrize("metric", [auc, ks])
def test_metrics_need_both_classes(metric):
    with pytest.raises(ValueError, match="bons e maus"):
        metric([1, 2, 3], [0, 0, 0])


# --- Tabela por cutoff -------------------------------------------------------
def test_cutoff_table_hand_case():
    table = cutoff_table(SCORES, TARGET, cutoffs=CUTOFFS)
    assert list(table["cutoff"]) == CUTOFFS
    assert list(table["n_approved"]) == [6, 4, 2, 0]
    assert list(table["n_bad"]) == [3, 1, 0, 0]
    assert list(table["n_good"]) == [3, 3, 2, 0]
    np.testing.assert_allclose(table["approval_rate"], [1, 4 / 6, 2 / 6, 0])
    np.testing.assert_allclose(table["bad_rate"], [0.5, 0.25, 0.0, np.nan])


def test_cutoff_table_approves_score_equal_to_cutoff():
    table = cutoff_table(SCORES, TARGET, cutoffs=[300])
    assert table["n_approved"].iloc[0] == 4  # 300, 400, 500, 600


def test_cutoff_table_default_grid_is_0_to_1000_step_10():
    table = cutoff_table(SCORES, TARGET)
    assert table["cutoff"].iloc[0] == 0
    assert table["cutoff"].iloc[-1] == 1000
    assert len(table) == 101


# --- Resultado em R$ ---------------------------------------------------------
def test_expected_profit_hand_case():
    # ticket 1000, margem 10% -> bom rende 100; LGD 50% -> mau perde 500
    table = cutoff_table(SCORES, TARGET, cutoffs=CUTOFFS)
    profit = expected_profit(table, ticket=1_000, margin=0.10, lgd=0.50)
    np.testing.assert_allclose(profit, [3 * 100 - 3 * 500, 3 * 100 - 500, 2 * 100, 0])


def test_optimal_cutoff_hand_case():
    table = cutoff_table(SCORES, TARGET, cutoffs=CUTOFFS)
    best = optimal_cutoff(table, ticket=1_000, margin=0.10, lgd=0.50)
    assert best["cutoff"] == 450
    assert best["expected_profit"] == pytest.approx(200)


def test_optimal_cutoff_tie_prefers_lower_cutoff():
    # bom +500, mau -500: cutoffs 250 e 450 empatam em +1000 -> fica o menor (aprova mais)
    table = cutoff_table(SCORES, TARGET, cutoffs=CUTOFFS)
    best = optimal_cutoff(table, ticket=1_000, margin=0.50, lgd=0.50)
    assert best["cutoff"] == 250
