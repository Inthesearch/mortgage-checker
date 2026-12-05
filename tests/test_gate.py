"""The CI eval gate: a mode below its bar must fail the run."""
from evals.run_evals import check_gate


def test_gate_passes_when_every_mode_meets_its_bar():
    assert check_gate({"agent": (20, 20), "retrieval": (12, 15), "ask": (11, 15)}) == []


def test_gate_names_the_mode_that_misses_its_bar():
    assert check_gate({"agent": (20, 20), "ask": (8, 15)}) == ["ask"]


def test_gate_ignores_a_mode_with_no_bar():
    assert check_gate({"made_up_mode": (0, 5)}) == []
