"""Formatação de números no padrão brasileiro (R$ e %)."""

from __future__ import annotations

import pandas as pd


def brl(x: float) -> str:
    s = f"{abs(x):,.0f}".replace(",", ".")
    return f"-R$ {s}" if x < 0 else f"R$ {s}"


def brl_compact(x: float) -> str:
    """R$ em milhões/mil para caber nos cards de métrica."""
    for div, suffix in ((1e9, "bi"), (1e6, "mi"), (1e3, "mil")):
        if abs(x) >= div:
            return f"R$ {x / div:.2f} {suffix}".replace(".", ",").replace("R$ -", "-R$ ")
    return brl(x)


def pct(x: float, digits: int = 1) -> str:
    return "—" if pd.isna(x) else f"{x:.{digits}%}".replace(".", ",")
