"""Baseline de regressão logística que transforma PD em score 0-1000."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from cutoff.data import DEFAULT_SEED, FEATURES, TARGET
from cutoff.features import GMSCCleaner
from cutoff.simulator import auc, ks


@dataclass
class TrainResult:
    model: Pipeline
    test_scores: pd.DataFrame  # colunas: score, target (só o conjunto de teste)
    train_auc: float
    test_auc: float
    test_ks: float


def build_pipeline(seed: int = DEFAULT_SEED) -> Pipeline:
    """Trata outliers, imputa missing pela mediana, padroniza e ajusta uma logística.

    O tratamento (``GMSCCleaner``) remove os códigos 96/98 dos atrasos, limita
    utilização e DebtRatio no p99 do treino e usa log da renda: no dado real, a AUC
    sobe de ~0,69 para ~0,85. A padronização não muda as previsões da logística, mas
    deixa os coeficientes comparáveis entre si e ajuda o otimizador a convergir.
    """
    return make_pipeline(
        GMSCCleaner(),
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1_000, random_state=seed),
    )


def pd_to_score(pd_: np.ndarray) -> np.ndarray:
    """Converte probabilidade de default em score 0-1000 (alto = bom)."""
    return np.rint((1 - np.asarray(pd_)) * 1000).astype(int)


def train_baseline(
    df: pd.DataFrame, test_size: float = 0.3, seed: int = DEFAULT_SEED
) -> TrainResult:
    """Split estratificado treino/teste, treina a logística e pontua o teste."""
    x, y = df[FEATURES], df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=seed
    )
    model = build_pipeline(seed).fit(x_train, y_train)

    train_score = pd_to_score(model.predict_proba(x_train)[:, 1])
    test_score = pd_to_score(model.predict_proba(x_test)[:, 1])
    test_scores = pd.DataFrame({"score": test_score, "target": y_test.to_numpy()})

    return TrainResult(
        model=model,
        test_scores=test_scores,
        train_auc=auc(train_score, y_train),
        test_auc=auc(test_score, y_test),
        test_ks=ks(test_score, y_test),
    )


def save_scores(scores: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(path, index=False)
    return path
