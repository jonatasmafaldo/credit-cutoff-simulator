import numpy as np
import pytest

from cutoff.formatting import brl, brl_compact, pct


@pytest.mark.parametrize(
    ("value", "expected"),
    [(7_428_250, "R$ 7.428.250"), (-3_500, "-R$ 3.500"), (0, "R$ 0")],
)
def test_brl(value, expected):
    assert brl(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (7_428_250, "R$ 7,43 mi"),
        (-1_234_567, "-R$ 1,23 mi"),
        (950_000, "R$ 950,00 mil"),
        (2_500_000_000, "R$ 2,50 bi"),
        (420, "R$ 420"),
    ],
)
def test_brl_compact(value, expected):
    assert brl_compact(value) == expected


def test_pct_uses_comma_and_handles_nan():
    assert pct(0.0533, 2) == "5,33%"
    assert pct(0.946) == "94,6%"
    assert pct(np.nan) == "—"
