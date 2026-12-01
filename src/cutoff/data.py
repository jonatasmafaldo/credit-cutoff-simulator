"""Carga de dados: Give Me Some Credit (Kaggle) e gerador sintético com o mesmo schema.

O sintético é escrito com os **nomes crus** do Kaggle, então `load_gmsc` serve para os dois.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "target"

# Nome cru no CSV do Kaggle -> nome usado no projeto
COLUMN_MAP: dict[str, str] = {
    "SeriousDlqin2yrs": TARGET,
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}
RAW_COLUMNS: list[str] = list(COLUMN_MAP)
FEATURES: list[str] = [c for c in COLUMN_MAP.values() if c != TARGET]

DEFAULT_SEED = 42


def load_gmsc(path: str | Path) -> pd.DataFrame:
    """Lê o CSV (real `cs-training.csv` ou sintético) e devolve colunas em snake_case.

    Descarta a coluna de índice sem nome do arquivo do Kaggle, se existir.
    """
    return standardize(pd.read_csv(path))


def standardize(raw: pd.DataFrame) -> pd.DataFrame:
    """Valida o schema cru do GMSC e renomeia para snake_case (sem IO)."""
    df = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")])
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes: {sorted(missing)}")
    df = df[RAW_COLUMNS].rename(columns=COLUMN_MAP)
    df[TARGET] = df[TARGET].astype(int)
    return df


def make_synthetic(n: int = 50_000, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Gera uma base com o schema cru do Give Me Some Credit.

    Um fator latente de risco gera atrasos correlacionados entre si; o target vem de uma
    logística "verdadeira" sobre as variáveis, calibrada para bad rate ~7% (como no real).
    Renda e dependentes têm missing, como no arquivo real.
    """
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=n)  # fator latente: maior = mais arriscado

    age = np.clip(rng.normal(52, 15, n), 21, 95).round().astype(int)
    income = np.exp(rng.normal(np.log(5_400), 0.7, n)).round()
    utilization = rng.beta(0.6, 1.2, n) * np.exp(0.35 * risk)
    debt_ratio = np.exp(rng.normal(np.log(0.35), 0.8, n))
    open_lines = rng.poisson(8, n)
    real_estate = rng.poisson(1, n)
    dependents = rng.poisson(0.75, n).astype(float)
    late_30_59 = rng.poisson(0.25 * np.exp(0.8 * risk))
    late_60_89 = rng.poisson(0.06 * np.exp(0.9 * risk))
    late_90 = rng.poisson(0.06 * np.exp(1.0 * risk))

    logit = (
        -3.9
        + 1.8 * np.minimum(utilization, 1.5)
        + 0.45 * late_30_59
        + 0.70 * late_60_89
        + 0.80 * late_90
        - 0.025 * (age - 52)
        - 0.30 * (np.log(income) - np.log(5_400))
        + 0.15 * np.log(debt_ratio / 0.35)
    )
    target = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    # missing depois de gerar o target (o "missing" não muda o risco verdadeiro)
    income[rng.random(n) < 0.20] = np.nan
    dependents[rng.random(n) < 0.025] = np.nan

    return pd.DataFrame(
        {
            "SeriousDlqin2yrs": target,
            "RevolvingUtilizationOfUnsecuredLines": utilization.round(6),
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
            "DebtRatio": debt_ratio.round(6),
            "MonthlyIncome": income,
            "NumberOfOpenCreditLinesAndLoans": open_lines,
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": real_estate,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
            "NumberOfDependents": dependents,
        }
    )
