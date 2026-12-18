"""Compare the original HHEM verdict with the hybrid on labeled examples."""

import json
from pathlib import Path

from validator import HHEMScorer, THRESHOLD, validate


def summarize(cases, verdicts):
    """Count false approvals, missed supported claims, and review requests."""
    return {
        "false supported": sum(case["expected"] != "supported" and verdict == "supported" for case, verdict in zip(cases, verdicts)),
        "supported missed": sum(case["expected"] == "supported" and verdict != "supported" for case, verdict in zip(cases, verdicts)),
        "needs review": verdicts.count("needs review"),
    }


def main():
    """Run the model once per case and compare both decision methods."""
    data = json.loads(Path(__file__).with_name("evaluation_cases.json").read_text(encoding="utf-8"))
    scorer = HHEMScorer()
    for group, cases in data.items():
        baseline, hybrid = [], []
        checked_passages = 0
        passage_problems = 0
        print(f"\n{group.upper()} ({len(cases)} cases)")
        for case in cases:
            result = validate(case["reference"], case["answer"], scorer)[0]
            original = "supported" if result["score"] >= THRESHOLD else "not confirmed"
            baseline.append(original)
            hybrid.append(result["verdict"])
            if "expected_passage" in case:
                checked_passages += 1
                passage_problems += result["reference_passage"] != case["expected_passage"]
            print(f"{case['name']}: expected={case['expected']}; model={original}; hybrid={result['verdict']}")
        print(f"Model only: {summarize(cases, baseline)}")
        print(f"Hybrid:     {summarize(cases, hybrid)}")
        print(f"Passage missing or different: {passage_problems}/{checked_passages} annotated cases")


if __name__ == "__main__":
    main()
