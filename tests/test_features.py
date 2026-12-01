import numpy as np
import pandas as pd
import pytest

from cutoff.data import FEATURES
from cutoff.features import GMSCCleaner


def make_df(**overrides) -> pd.DataFrame:
    """Base de 100 clientes "normais"; overrides trocam colunas inteiras."""
    n = 100
    base = {col: np.zeros(n) for col in FEATURES}
    base["revolving_utilization"] = np.linspace(0, 0.99, n)  # p99 = 0.9801
    base["debt_ratio"] = np.linspace(0, 99, n)  # p99 = 98.01
    base["monthly_income"] = np.full(n, 5_000.0)
    base["age"] = np.full(n, 40.0)
    base.update(overrides)
    return pd.DataFrame(base)


def test_special_codes_96_98_become_missing_with_flag():
    late = np.zeros(100)
    late[:3] = [96, 98, 2]
    out = GMSCCleaner().fit_transform(make_df(late_90=late))
    assert np.isnan(out["late_90"].iloc[0]) and np.isnan(out["late_90"].iloc[1])
    assert out["late_90"].iloc[2] == 2  # contagem normal fica como está
    assert list(out["late_special_code"].iloc[:3]) == [1, 1, 0]


def test_caps_are_learned_on_fit_and_applied_on_transform():
    cleaner = GMSCCleaner().fit(make_df())
    new = make_df(revolving_utilization=np.full(100, 50_708.0), debt_ratio=np.full(100, 329_664.0))
    out = cleaner.transform(new)
    # o teto vem do fit (p99 da base de treino), não dos dados novos
    assert out["revolving_utilization"].max() == pytest.approx(0.9801)
    assert out["debt_ratio"].max() == pytest.approx(98.01)


def test_income_gets_log_and_missing_flag():
    income = np.full(100, 5_000.0)
    income[0] = np.nan
    out = GMSCCleaner().fit_transform(make_df(monthly_income=income))
    assert out["income_missing"].iloc[0] == 1 and out["income_missing"].iloc[1] == 0
    assert out["monthly_income"].iloc[1] == pytest.approx(np.log1p(5_000))
    assert np.isnan(out["monthly_income"].iloc[0])  # o imputer do pipeline cuida depois


def test_does_not_mutate_input():
    df = make_df(late_90=np.full(100, 98.0))
    before = df.copy()
    GMSCCleaner().fit_transform(df)
    pd.testing.assert_frame_equal(df, before)


def test_output_columns_are_features_plus_flags():
    out = GMSCCleaner().fit_transform(make_df())
    assert list(out.columns) == [*FEATURES, "late_special_code", "income_missing"]
