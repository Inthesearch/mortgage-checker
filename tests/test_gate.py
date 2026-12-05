"""The CI eval gate: a mode below its bar must fail the run.

The bars in `evals/bars.json` are mine to change, so these tests read them
instead of repeating the numbers. A test that hard-codes a bar fails every time
I re-tune one, which teaches me to ignore it.
"""
import json

from evals.run_evals import BARS, check_gate

BAR = json.loads(BARS.read_text(encoding="utf-8"))
MODES_WITH_BARS = sorted(k for k in BAR if not k.startswith("_"))


def _at_bar():
    """A result set that exactly meets every bar."""
    return {name: (BAR[name], BAR[name] + 5) for name in MODES_WITH_BARS}


def test_every_mode_has_a_bar():
    assert MODES_WITH_BARS, "bars.json has no bars"


def test_gate_passes_when_every_mode_meets_its_bar():
    assert check_gate(_at_bar()) == []


def test_gate_passes_when_a_mode_beats_its_bar():
    results = _at_bar()
    first = MODES_WITH_BARS[0]
    results[first] = (BAR[first] + 1, BAR[first] + 5)
    assert check_gate(results) == []


def test_gate_names_the_mode_that_misses_its_bar_by_one():
    results = _at_bar()
    first = MODES_WITH_BARS[0]
    results[first] = (BAR[first] - 1, BAR[first] + 5)
    assert check_gate(results) == [first]


def test_gate_names_every_mode_that_misses():
    results = {name: (BAR[name] - 1, BAR[name] + 5) for name in MODES_WITH_BARS}
    assert sorted(check_gate(results)) == MODES_WITH_BARS


def test_gate_ignores_a_mode_with_no_bar():
    assert check_gate({"made_up_mode": (0, 5)}) == []


def test_note_keys_are_not_treated_as_bars():
    """The `_note` keys in bars.json are documentation, not modes."""
    assert all(isinstance(BAR[k], int) for k in MODES_WITH_BARS)
    assert any(k.startswith("_") for k in BAR)
