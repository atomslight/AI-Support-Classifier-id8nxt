"""Optional tests that download and exercise the real classifier."""

import json
import os
from pathlib import Path
import unittest

from validator import HHEMScorer, validate


@unittest.skipUnless(os.environ.get("RUN_MODEL_TESTS") == "1", "Set RUN_MODEL_TESTS=1 to run the model")
class ModelTests(unittest.TestCase):
    """Check a few examples against the real model, not a fake scorer."""

    @classmethod
    def setUpClass(cls):
        """Load the model only once for all tests in this class."""
        cls.scorer = HHEMScorer()

    def test_three_examples(self):
        """Check the supported, unsupported, and mixed assignment cases."""
        path = Path(__file__).resolve().parent.parent / "examples.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        expected = [["supported"], ["not confirmed"], ["supported", "not confirmed"]]
        for case, verdicts in zip(cases, expected):
            with self.subTest(case=case["name"]):
                results = validate(case["reference"], case["answer"], self.scorer)
                self.assertEqual([result["verdict"] for result in results], verdicts)

    def test_paraphrase_number_negation_and_combined_claims(self):
        """Check difficult wording and document sentence-level classification."""
        reference = "Customers can return unused items within 30 days of delivery."
        cases = [
            ("Unused items may be sent back within 30 days of delivery.", "supported"),
            ("Customers can return unused items within 60 days of delivery.", "not confirmed"),
            ("Customers cannot return unused items within 30 days of delivery.", "needs review"),
            ("Customers can return unused items within 30 days of delivery and refunds are issued within 24 hours.", "not confirmed"),
        ]
        for answer, expected in cases:
            with self.subTest(answer=answer):
                results = validate(reference, answer, self.scorer)
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["verdict"], expected)

    def test_tumblr_negation_is_not_approved(self):
        """Catch the reported negation error using the actual classifier."""
        reference = ("When you create an account on the Services, we’ll ask you for information such as your username, password, age, and email address. "
                     "Your posts, blogs, pages, and username are all visible to the public by default. "
                     "We do not receive or store your passwords for your Third Party Service accounts.")
        result = validate(reference, "Posts are not visible to the public by default.", self.scorer)[0]
        self.assertEqual(result["verdict"], "needs review")
        self.assertIn("negation", result["reason"])
