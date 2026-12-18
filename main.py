"""Run the claim checker from the terminal."""

import argparse
import json
from pathlib import Path
import sys

from validator import HHEMScorer, validate


def show_results(results):
    """Print each claim with its verdict and model score."""
    for result in results:
        print(f"\nClaim: {result['claim']}")
        print(f"Verdict: {result['verdict']}")
        print(f"Model score: {result['score']:.3f}")
        if result["word_score"] is not None:
            print(f"Word similarity: {result['word_score']:.3f}")
            print(f"Combined score: {result['combined_score']:.3f}")
        else:
            print("Word similarity: Not comparable")
        print(f"Reason: {result['reason']}")
        print(f"Possible reference passage: {result['reference_passage'] or 'No matching passage found'}")
        if result["passage_score"] is not None:
            print(f"Passage match score: {result['passage_score']:.3f}")


def main():
    """Read a TXT policy and pasted answer, or run the included examples."""
    parser = argparse.ArgumentParser(description="Check an answer against a policy.")
    parser.add_argument("reference", nargs="?", help="Path to a UTF-8 .txt policy")
    parser.add_argument("--examples", action="store_true", help="Run the three example cases")
    args = parser.parse_args()
    if args.examples and args.reference:
        parser.error("Choose a reference file or --examples, not both.")
    if not args.examples and not args.reference:
        parser.error("Provide a reference file or use --examples.")

    try:
        if args.examples:
            cases = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
        else:
            path = Path(args.reference)
            if path.suffix.lower() != ".txt":
                raise ValueError("Please provide a UTF-8 .txt reference file.")
            reference = path.read_text(encoding="utf-8-sig")
            answer = input("Paste the answer and press Enter: ")
            cases = [{"name": path.name, "reference": reference, "answer": answer}]

        print("Loading the model (the first run downloads it)...", file=sys.stderr)
        scorer = HHEMScorer()
        for case in cases:
            print(f"\n--- {case['name']} ---")
            show_results(validate(case["reference"], case["answer"], scorer))
    except (OSError, ValueError, ImportError, EOFError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
