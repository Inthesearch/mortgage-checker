"""Tests for the eval checks themselves."""
from evals.run_evals import check_routing


def test_rule_question_routed_to_search_rules_passes():
    assert check_routing("search_rules", "search_rules") == []


def test_application_routed_to_search_rules_fails():
    problems = check_routing("assess", "search_rules")
    assert len(problems) == 1
    assert "search_rules" in problems[0] and "assess" in problems[0]


def test_application_routed_to_assess_passes():
    assert check_routing("assess", "assess") == []
