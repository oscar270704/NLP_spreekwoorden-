import math

import pytest

from spreekwoord.annotation import cohen_kappa, confusion, expected_agreement, percent_agreement


def table(cells):
    """Maak twee labelreeksen uit een kruistabel {(label_A, label_B): aantal}."""
    a, b = [], []
    for (x, y), n in cells.items():
        a += [x] * n
        b += [y] * n
    return a, b


def test_worked_example_from_the_plan():
    # 30 items: A en B zeggen allebei "bekend" bij 16, allebei "onbekend" bij 8.
    a, b = table({("bekend", "bekend"): 16, ("bekend", "onbekend"): 4,
                  ("onbekend", "bekend"): 2, ("onbekend", "onbekend"): 8})
    assert percent_agreement(a, b) == pytest.approx(0.80)
    assert expected_agreement(a, b) == pytest.approx(20 / 30 * 18 / 30 + 10 / 30 * 12 / 30)
    assert cohen_kappa(a, b) == pytest.approx((0.8 - 16 / 30) / (1 - 16 / 30))
    assert math.isclose(cohen_kappa(a, b), 0.5714, abs_tol=1e-4)


def test_perfect_and_chance_agreement():
    a = ["spreekwoord", "gezegde", "zegswijze", "geen"] * 3
    assert cohen_kappa(a, a) == 1
    # B geeft het omgekeerde patroon: geen overeenstemming boven toeval
    a, b = table({("x", "y"): 5, ("y", "x"): 5})
    assert cohen_kappa(a, b) == pytest.approx(-1)


def test_kappa_undefined_when_both_use_one_label():
    assert cohen_kappa(["gezegde"] * 4, ["gezegde"] * 4) is None


def test_confusion_rows_are_annotator_a():
    m = confusion(["s", "s", "g"], ["s", "g", "g"], ["s", "g"])
    assert m == [[1, 1], [0, 1]]


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        percent_agreement(["s"], ["s", "g"])



def test_wilson_interval_known_value_and_edges():
    from spreekwoord.annotation import wilson_interval

    lo, hi = wilson_interval(24, 30)  # 80 % van 30 items
    assert lo == pytest.approx(0.627, abs=1e-3) and hi == pytest.approx(0.905, abs=1e-3)
    assert wilson_interval(0, 10)[0] == pytest.approx(0, abs=1e-12) and wilson_interval(10, 10)[1] == 1
    assert wilson_interval(10, 10)[0] < 1  # ook bij 10/10 blijft er onzekerheid
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
