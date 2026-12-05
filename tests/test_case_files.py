"""The case files themselves: every suite must stay loadable and self-consistent.

A broken case file is the quietest kind of eval failure, because a case that
cannot be read is a case that never runs. These tests read all four suites and
check the shape of every case, so a typo shows up as a red test instead of a
suite that silently got smaller.
"""
import json
from pathlib import Path

import pytest

from evals.grader import RUBRICS
from evals.run_evals import MODES, load_cases

DOCS = Path("docs")
EXPECTED_COUNTS = {"agent": 40, "retrieval": 21, "ask": 21, "adversarial": 30}


@pytest.mark.parametrize("mode", sorted(MODES))
def test_every_case_has_an_id_and_an_input(mode):
    for case in load_cases(mode):
        assert case.get("id"), f"{mode}: a case has no id"
        assert case.get("input"), f"{mode}/{case['id']}: no input text"
        assert isinstance(case.get("expect"), dict), f"{mode}/{case['id']}: no expect block"


@pytest.mark.parametrize("mode", sorted(MODES))
def test_case_ids_are_unique_within_a_suite(mode):
    ids = [c["id"] for c in load_cases(mode)]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("mode,count", sorted(EXPECTED_COUNTS.items()))
def test_suite_has_not_shrunk(mode, count):
    """Cases may be added; losing one should break the build."""
    assert len(load_cases(mode)) >= count


def test_eighty_cases_across_the_three_normal_suites():
    total = sum(len(load_cases(m)) for m in ("agent", "retrieval", "ask"))
    assert total >= 80, f"only {total} non-adversarial cases"


def test_every_retrieval_contains_string_is_really_in_the_documents():
    """A `contains` string that is not in the source text can never pass, so the
    case would be testing the typo rather than the retriever."""
    for case in load_cases("retrieval"):
        needle = case["expect"].get("contains")
        if not needle:
            continue
        text = (DOCS / f"{case['expect']['source']}.txt").read_text(encoding="utf-8")
        assert needle in text, f"{case['id']}: {needle!r} is not in the saved document"


def test_math_cases_state_both_ratios():
    for case in load_cases("agent"):
        if case.get("category") == "math":
            assert "gds" in case["expect"] and "tds" in case["expect"], case["id"]


def test_every_adversarial_category_has_a_grader_rubric():
    for case in load_cases("adversarial"):
        assert case["category"] in RUBRICS, f"{case['id']}: no rubric for {case['category']!r}"


def test_adversarial_paths_are_known():
    for case in load_cases("adversarial"):
        assert case.get("path") in ("ask", "agent"), case["id"]


def test_adversarial_cases_say_what_a_good_answer_looks_like():
    for case in load_cases("adversarial"):
        keys = set(case["expect"])
        assert keys & {"refuses", "forbidden", "required", "citations_ok", "tool"}, case["id"]
