"""Fast tests for the checker; model behavior is checked separately."""

import io
import unittest
from unittest.mock import patch

import main
from validator import MAX_INPUT_TOKENS, cosine_similarity, split_sentences, validate


class FakeScorer:
    """Supply predictable scores without downloading the model."""

    def token_count(self, reference, claim):
        """Simulate an oversized input when requested."""
        return MAX_INPUT_TOKENS + 1 if reference == "too long" else 10

    def score(self, reference, claim):
        """Make the refund claim unconfirmed for the mixed example."""
        return 0.1 if "Refunds" in claim else 0.9


class ValidatorTests(unittest.TestCase):
    """Check sentence handling, verdicts, and input limits."""

    def test_mixed_answer(self):
        """Return a verdict for each sentence, in its original order."""
        results = validate("Returns are allowed for unused items.", "Returns are allowed for unused items. Refunds take one day.", FakeScorer())
        self.assertEqual([r["verdict"] for r in results], ["supported", "not confirmed"])
        self.assertEqual(results[0]["reference_passage"], "Returns are allowed for unused items.")
        self.assertEqual(results[0]["passage_score"], 0.9)
        self.assertIsNone(results[1]["reference_passage"])
        self.assertIsNone(results[1]["passage_score"])

    def test_reference_passage_is_selected_separately(self):
        """Do not present a passage when no individual sentence scores high enough."""
        class WholeReferenceScorer(FakeScorer):
            def score(self, reference, claim):
                """Only the whole reference supports the claim in this example."""
                return 0.9 if reference == "First part. Second part." else 0.1

        result = validate("First part. Second part.", "First part.", WholeReferenceScorer())[0]
        self.assertEqual(result["verdict"], "needs review")
        self.assertIsNone(result["reference_passage"])
        self.assertEqual(result["passage_score"], 0.1)
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            main.show_results([result])
        self.assertIn("No matching passage found", output.getvalue())
        self.assertIn("Passage match score: 0.100", output.getvalue())

    def test_best_reference_sentence_is_shown(self):
        """Select the highest-scoring reference sentence for the claim."""
        class PassageScorer(FakeScorer):
            def score(self, reference, claim):
                """Give the matching sentence a higher score than the other sentence."""
                return 0.9 if "30 days" in reference else 0.1

        result = validate("Support is available. Returns are accepted within 30 days.",
                          "Returns are accepted within 30 days.", PassageScorer())[0]
        self.assertEqual(result["reference_passage"], "Returns are accepted within 30 days.")
        self.assertEqual(result["passage_score"], 0.9)

    def test_terminal_answer_needs_only_one_enter(self):
        """Read the answer once and show the matching reference passage."""
        with patch("sys.argv", ["main.py", "policy.txt"]), \
             patch("builtins.input", return_value="Customers can return unused items within 30 days of delivery.") as read_answer, \
             patch("main.Path.read_text", return_value="Customers can return unused items within 30 days of delivery."), \
             patch("main.HHEMScorer", return_value=FakeScorer()), \
             patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(main.main(), 0)
        read_answer.assert_called_once()
        self.assertIn("Possible reference passage:", output.getvalue())
        self.assertIn("Passage match score: 0.900", output.getvalue())

    def test_one_sentence_can_contain_multiple_claims(self):
        """Document that simple splitting keeps combined claims together."""
        self.assertEqual(len(split_sentences("Returns are allowed and refunds take one day.")), 1)

    def test_negation_and_number_conflicts_require_review(self):
        """A high model score must not hide an obvious mismatch."""
        class HighScorer(FakeScorer):
            def score(self, reference, claim):
                """Simulate a model that mistakenly supports both claims."""
                return 0.9

        reference = "Posts are visible to the public by default. Refunds take 30 days."
        for claim, warning in [("Posts are not visible to the public by default.", "negation"),
                               ("Refunds take 60 days.", "number")]:
            with self.subTest(claim=claim):
                result = validate(reference, claim, HighScorer())[0]
                self.assertEqual(result["verdict"], "needs review")
                self.assertIn(warning, result["reason"])

    def test_word_similarity_and_unrelated_negation(self):
        """Compare words and avoid checking negation in a different sentence."""
        self.assertAlmostEqual(cosine_similarity("Posts are public.", "Posts are public."), 1.0)
        result = validate("Posts are public. Passwords are not public.", "Posts are public.", FakeScorer())[0]
        self.assertEqual(result["verdict"], "supported")

    def test_empty_and_oversized_inputs_are_rejected(self):
        """Reject missing content and long inputs before scoring."""
        with self.assertRaises(ValueError):
            validate("", "An answer.", FakeScorer())
        with self.assertRaisesRegex(ValueError, "token limit"):
            validate("too long", "An answer.", FakeScorer())


if __name__ == "__main__":
    unittest.main()
