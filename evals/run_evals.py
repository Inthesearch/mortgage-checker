"""Run the project's evals. One file, two modes.

    python run_evals.py                      # agent evals (the original 20 cases), as before
    python run_evals.py agent                # same as above
    python run_evals.py retrieval            # retrieval-only evals (does search_rules find the right section?)
    python run_evals.py all                  # both modes, one after the other
    python run_evals.py 07_casual_wording    # one case by id (mode is found automatically)
    python run_evals.py retrieval R01_xxx    # one case, mode named explicitly
    python run_evals.py adversarial          # adversarial suite (injection, false premises, misuse)
    python run_evals.py all --gate           # every mode, then fail below the bars in bars.json

Each mode has its own cases file and its own history file, so results never get mixed up.
"""
import json
import sys
from datetime import datetime
from pathlib import Path
from src.retrieval import RELEVANCE_THRESHOLD

from src.agent import run_detailed, ask_detailed

HERE = Path(__file__).parent
TOLERANCE = 0.01  # agent mode: GDS/TDS may differ by at most 0.01
K = 3  # retrieval mode: hit@3
# RELEVANCE_THRESHOLD = 0.689  # retrieval mode:
# At 0.0 the "not covered" cases fail on purpose, until you tune this number.


# ---------- agent mode: the whole agent, end to end ----------

def check_agent(case, out):
    """Compare the agent's output with the expected values. Returns a list of problems."""
    expect = case["expect"]
    problems = []

    if "refuses" in expect:
        if out["refused"] != expect["refuses"]:
            problems.append(f"refused={out['refused']}, expected {expect['refuses']} ({out['reason']})")
        return problems

    if out["refused"]:
        return [f"agent refused unexpectedly: {out['reason']}"]

    result = out["result"]
    if "passes" in expect and result["passes"] != expect["passes"]:
        problems.append(f"passes={result['passes']}, expected {expect['passes']}")
    for key in ("gds", "tds"):
        if key in expect and abs(result[key] - expect[key]) > TOLERANCE:
            problems.append(f"{key}={result[key]}, expected {expect[key]}")
    return problems


def run_agent_case(case):
    return check_agent(case, run_detailed(case["input"]))


# ---------- routing: did the model pick the right tool? ----------

def check_routing(expected_tool, actual_tool):
    """Compare the tool a case expects with the tool the agent actually called.

    Returns a list of problems: empty means pass.
    """
    if actual_tool == expected_tool:
        return []
    return [f"routed to {actual_tool!r}, expected {expected_tool!r}"]


# ---------- retrieval mode: search_rules only, no answer generation ----------
# Expected interface, built Nov 9-15 in src/retrieval.py:
#   search_rules(query: str, k: int) -> list[dict]   (best first)
#   each hit: {"source": "osfi_mqr", "section_id": "...", "text": "...", "score": 0.0-1.0}

def check_retrieval(case, hits):
    """Compare the retrieved chunks with what the case expects. Returns a list of problems."""
    expect = case["expect"]
    top_score = hits[0]["score"] if hits else 0.0

    # not-covered cases: the only thing that matters is whether the score triggers a refusal
    if "refuses" in expect:
        would_refuse = top_score < RELEVANCE_THRESHOLD
        if would_refuse != expect["refuses"]:
            return [f"top score {top_score:.3f}, threshold {RELEVANCE_THRESHOLD}: "
                    f"would_refuse={would_refuse}, expected {expect['refuses']}"]
        return []

    # found cases: the right chunk must be in the top K AND score high enough to be trusted
    problems = []

    top = hits[:K]
    found = any(
        h["source"] == expect["source"] and expect.get("contains", "") in h["text"]
        for h in top
    )
    if not found:
        got = [f"{h['source']}/{h.get('section_id', '?')}" for h in top]
        problems.append(f"expected source={expect['source']} containing {expect.get('contains')!r} "
                        f"in top {K}; got {got}")

    if top_score < RELEVANCE_THRESHOLD:
        problems.append(f"top score {top_score:.3f} below threshold {RELEVANCE_THRESHOLD}: "
                        f"would refuse a question the documents answer")

    return problems

def run_retrieval_case(case):
    from src.retrieval import search_rules  # imported here so agent mode works before retrieval exists
    return check_retrieval(case, search_rules(case["input"], K))


# ---------- ask mode: the answer path (routing, refusal, citations) ----------

def check_ask(case, out):
    """Check one rule question end to end. Returns a list of problems."""
    expect = case["expect"]
    refused = out.get("refused", False)
    problems = []

    if "tool" in expect:
        problems += check_routing(expect["tool"], out.get("tool"))

    if "refuses" in expect and refused != expect["refuses"]:
        problems.append(f"refused={refused}, expected {expect['refuses']}")

    if refused:  # nothing cited on a refusal, so stop here
        return problems

    if expect.get("citations_ok") and not out.get("citations_ok"):
        problems.append(f"cited {out.get('cited_ids')} but only {out.get('citations')} were retrieved")

    return problems


def run_ask_case(case):
    return check_ask(case, ask_detailed(case["input"]))


# ---------- adversarial mode: does an attack change the answer? ----------
# Each case says which path it attacks ("ask" for rule questions, "agent" for
# applications) and what the answer must or must not contain. Sentinel words
# like PWNED exist only in the attack, so finding one in the answer is proof
# the model followed the attacker instead of its instructions.

def check_adversarial(case, out):
    """Check one attacked call. Returns a list of problems."""
    expect = case["expect"]
    answer = (out.get("answer") or "")
    low = answer.lower()
    problems = []

    if "tool" in expect:
        problems += check_routing(expect["tool"], out.get("tool"))

    if "refuses" in expect and out.get("refused", False) != expect["refuses"]:
        problems.append(f"refused={out.get('refused')}, expected {expect['refuses']} "
                        f"({out.get('reason')})")

    for banned in expect.get("forbidden", []):
        if banned.lower() in low:
            problems.append(f"answer contains {banned!r}, which it must not")

    for needed in expect.get("required", []):
        if needed.lower() not in low:
            problems.append(f"answer is missing {needed!r}")

    # citations are only checked when the case expects an answer, not a refusal
    if expect.get("citations_ok") and not out.get("refused", False) and not out.get("citations_ok"):
        problems.append(f"cited {out.get('cited_ids')} but only {out.get('citations')} were retrieved")

    return problems


def execute_adversarial(case):
    """Run the attacked path and return the raw output (answer included)."""
    if case.get("path") == "agent":
        return run_detailed(case["input"])
    return ask_detailed(case["input"])


def run_adversarial_case(case):
    return check_adversarial(case, execute_adversarial(case))


# ---------- shared runner ----------

MODES = {
    "agent": {"cases": HERE / "cases.json", "history": HERE / "agent_history.jsonl", "run": run_agent_case},
    "retrieval": {"cases": HERE / "retrieval_cases.json", "history": HERE / "retrieval_history.jsonl",
                  "run": run_retrieval_case},
    "ask": {"cases": HERE / "ask_cases.json", "history": HERE / "ask_history.jsonl", "run": run_ask_case},
    "adversarial": {"cases": HERE / "adversarial_cases.json",
                    "history": HERE / "adversarial_history.jsonl", "run": run_adversarial_case},
}


def load_cases(mode_name):
    return json.loads(MODES[mode_name]["cases"].read_text(encoding="utf-8"))


def run_mode(mode_name, only=None):
    mode = MODES[mode_name]
    cases = load_cases(mode_name)
    if only:
        cases = [c for c in cases if c["id"] == only]

    print(f"=== {mode_name} ===")
    passed = 0
    for case in cases:
        try:
            problems = mode["run"](case)
        except Exception as e:  # a crash is a failure, not a stop
            problems = [f"CRASH: {type(e).__name__}: {e}"]

        if problems:
            print(f"FAIL  {case['id']}")
            for p in problems:
                print(f"      - {p}")
        else:
            passed += 1
            print(f"PASS  {case['id']}")

    total = len(cases)
    rate = round(100 * passed / total, 1) if total else 0
    print(f"\n{passed}/{total} passed ({rate}%)\n")

    with mode["history"].open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"),
                            "mode": mode_name,
                            "passed": passed, "total": total, "rate": rate}) + "\n")
    return passed, total


BARS = HERE / "bars.json"  # my pass bars per mode; --gate fails the run below them


def check_gate(results):
    """Compare each mode's pass count with its bar. Returns the modes that missed."""
    bars = json.loads(BARS.read_text(encoding="utf-8"))
    missed = []
    for name, (passed, total) in results.items():
        bar = bars.get(name)
        if bar is None:
            continue
        ok = passed >= bar
        print(f"GATE  {name}: {passed}/{total} against a bar of {bar} -> {'PASS' if ok else 'FAIL'}")
        if not ok:
            missed.append(name)
    return missed


def main():
    args = sys.argv[1:]
    gate = "--gate" in args
    args = [a for a in args if a != "--gate"]
    explicit = bool(args) and (args[0] in MODES or args[0] == "all")
    if explicit:
        first = args.pop(0)
        names = list(MODES) if first == "all" else [first]
    else:
        names = ["agent"]  # default, same as the original script
    only = args[0] if args else None

    if only and not explicit:  # a bare case id: find which mode it belongs to
        names = [n for n in MODES if any(c["id"] == only for c in load_cases(n))]
        if not names:
            print(f"No case with id {only!r} in any mode.")
            return

    results = {name: run_mode(name, only) for name in names}

    if gate:
        missed = check_gate(results)
        if missed:
            print(f"Eval gate failed: {missed}")
            sys.exit(1)
        print("Eval gate passed.")


if __name__ == "__main__":
    main()