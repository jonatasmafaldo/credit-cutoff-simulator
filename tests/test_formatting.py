import numpy as np
import pytest

from cutoff.formatting import brl, money_unit, num, pct


@pytest.mark.parametrize(
    ("value", "expected"),
    [(7_428_250, "R$ 7.428.250"), (-3_500, "-R$ 3.500"), (0, "R$ 0")],
)
def test_brl(value, expected):
    assert brl(value) == expected


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        (7_428_250, (1e6, "R$ mi")),
        (-1_234_567, (1e6, "R$ mi")),
        (950_000, (1e3, "R$ mil")),
        (2_500_000_000, (1e9, "R$ bi")),
        (420, (1.0, "R$")),
    ],
)
def test_money_unit(reference, expected):
    assert money_unit(reference) == expected


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [(7.42825, 2, "7,43"), (-0.11525, 2, "-0,12"), (1234.5, 1, "1.234,5"), (0, 2, "0,00")],
)
def test_num(value, digits, expected):
    assert num(value, digits) == expected


def test_pct_uses_comma_and_handles_nan():
    assert pct(0.0533, 2) == "5,33%"
    assert pct(0.946) == "94,6%"
    assert pct(np.nan) == "—"
