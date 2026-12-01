"""Formatação de números no padrão brasileiro (R$ e %)."""

from __future__ import annotations

import pandas as pd


def brl(x: float) -> str:
    s = f"{abs(x):,.0f}".replace(",", ".")
    return f"-R$ {s}" if x < 0 else f"R$ {s}"


def money_unit(reference: float) -> tuple[float, str]:
    """Escolhe a escala (divisor, rótulo) para exibir valores na ordem de `reference`."""
    for div, label in ((1e9, "R$ bi"), (1e6, "R$ mi"), (1e3, "R$ mil")):
        if abs(reference) >= div:
            return div, label
    return 1.0, "R$"


def num(x: float, digits: int = 2) -> str:
    """Número no padrão brasileiro: 1.234,56."""
    s = f"{x:,.{digits}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x: float, digits: int = 1) -> str:
    return "—" if pd.isna(x) else f"{x:.{digits}%}".replace(".", ",")
