"""Tratamento das variáveis do Give Me Some Credit antes da logística.

Problemas conhecidos do arquivo real, que distorcem um modelo linear:
- Atrasos com 96/98: códigos especiais, não contagens ("98 atrasos" vira um valor enorme).
- Utilização do rotativo e DebtRatio com valores absurdos (até 50 mil e 330 mil).
  Quando a renda falta, o DebtRatio vem em valor absoluto em vez de razão.
- Renda com cauda longa e ~20% de missing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from cutoff.data import FEATURES

LATE_COLUMNS = ["late_30_59", "late_60_89", "late_90"]
SPECIAL_CODES = [96, 98]
CAPPED_COLUMNS = ["revolving_utilization", "debt_ratio"]


class GMSCCleaner(TransformerMixin, BaseEstimator):
    """Transformer do scikit-learn: os tetos são aprendidos no ``fit`` (só treino).

    Saída: as mesmas colunas de ``FEATURES`` tratadas + ``late_special_code`` e
    ``income_missing``. Missing continua NaN; a imputação é o passo seguinte do pipeline.
    """

    def __init__(self, cap_quantile: float = 0.99):
        self.cap_quantile = cap_quantile

    def fit(self, X: pd.DataFrame, y=None) -> GMSCCleaner:
        self.caps_ = {col: float(X[col].quantile(self.cap_quantile)) for col in CAPPED_COLUMNS}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[FEATURES].copy()

        special = out[LATE_COLUMNS].isin(SPECIAL_CODES)
        # o código especial é sinal de risco (bad rate ~55%): vira flag em vez de contagem
        out[LATE_COLUMNS] = out[LATE_COLUMNS].mask(special)

        for col, cap in self.caps_.items():
            out[col] = out[col].clip(upper=cap)

        income_missing = out["monthly_income"].isna()
        out["monthly_income"] = np.log1p(out["monthly_income"])

        out["late_special_code"] = special.any(axis=1).astype(int)
        out["income_missing"] = income_missing.astype(int)
        return out
