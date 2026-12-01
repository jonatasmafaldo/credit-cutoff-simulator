import pandas as pd
import pytest

from cutoff.data import FEATURES, RAW_COLUMNS, TARGET, load_gmsc, make_synthetic


def test_synthetic_has_raw_gmsc_schema():
    df = make_synthetic(n=1_000)
    assert list(df.columns) == RAW_COLUMNS


def test_synthetic_is_reproducible_with_same_seed():
    pd.testing.assert_frame_equal(make_synthetic(n=500, seed=7), make_synthetic(n=500, seed=7))


def test_synthetic_changes_with_seed():
    assert not make_synthetic(n=500, seed=1).equals(make_synthetic(n=500, seed=2))


def test_synthetic_bad_rate_close_to_real_dataset():
    bad_rate = make_synthetic(n=50_000)["SeriousDlqin2yrs"].mean()
    assert 0.05 < bad_rate < 0.09  # GMSC real: ~6.7%


def test_synthetic_has_missing_like_real_dataset():
    df = make_synthetic(n=10_000)
    assert df["MonthlyIncome"].isna().mean() == pytest.approx(0.20, abs=0.02)
    assert df["NumberOfDependents"].isna().any()


def test_load_gmsc_renames_and_drops_index_column(tmp_path):
    path = tmp_path / "cs-training.csv"
    make_synthetic(n=100).to_csv(path, index=True)  # o CSV do Kaggle tem índice sem nome
    df = load_gmsc(path)
    assert list(df.columns) == [TARGET, *FEATURES]
    assert set(df[TARGET].unique()) <= {0, 1}


def test_load_gmsc_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    make_synthetic(n=10).drop(columns=["age"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="age"):
        load_gmsc(path)
