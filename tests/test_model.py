import numpy as np
import pandas as pd
import pytest

from cutoff.data import make_synthetic, standardize
from cutoff.model import pd_to_score, save_scores, train_baseline


@pytest.fixture(scope="module")
def df():
    return standardize(make_synthetic(n=20_000))


@pytest.fixture(scope="module")
def result(df):
    return train_baseline(df)


def test_pd_to_score_maps_low_pd_to_high_score():
    assert list(pd_to_score([0.0, 0.0734, 0.5, 1.0])) == [1000, 927, 500, 0]


def test_test_set_size_and_stratification(df, result):
    assert len(result.test_scores) == int(round(0.3 * len(df)))
    # estratificação: bad rate do teste igual ao da base (até arredondamento)
    assert result.test_scores["target"].mean() == pytest.approx(df["target"].mean(), abs=1e-3)


def test_scores_are_integers_between_0_and_1000(result):
    scores = result.test_scores["score"]
    assert scores.between(0, 1000).all()
    assert pd.api.types.is_integer_dtype(scores)


def test_model_separates_goods_from_bads(result):
    assert result.test_auc > 0.70
    assert result.test_ks > 0.25
    # treino e teste próximos: logística simples não deve sobreajustar
    assert abs(result.train_auc - result.test_auc) < 0.03


def test_training_is_deterministic(df, result):
    again = train_baseline(df)
    pd.testing.assert_frame_equal(result.test_scores, again.test_scores)


def test_save_scores_round_trip(tmp_path, result):
    path = save_scores(result.test_scores, tmp_path / "out" / "scores.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(path), result.test_scores)


def test_model_is_robust_to_real_dataset_outliers(df, result):
    # injeta os problemas do arquivo real: códigos 96/98 e valores absurdos
    dirty = df.copy()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(dirty), 200, replace=False)
    dirty.loc[idx[:100], "late_90"] = 98
    dirty.loc[idx[100:], "revolving_utilization"] = 50_000
    dirty.loc[idx[:50], "debt_ratio"] = 300_000
    assert train_baseline(dirty).test_auc > result.test_auc - 0.01
