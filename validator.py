"""Check whether each sentence in an answer is supported by a reference."""

import re

MODEL_NAME = "vectara/hallucination_evaluation_model"
# Pin the model code and weights so an upstream change cannot alter the checker.
MODEL_REVISION = "de9a5e6"
MAX_INPUT_TOKENS = 512  # Our conservative limit, not a documented HHEM hard limit.
THRESHOLD = 0.5  # A starting cutoff, not a guarantee of correctness.


def split_sentences(text):
    """Treat each sentence as one claim; a sentence may contain several claims."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


class HHEMScorer:
    """Load the local classifier once and reuse it for each claim."""

    def __init__(self):
        """Download the pinned model on first use and run it on the CPU."""
        from transformers import AutoModelForSequenceClassification

        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, revision=MODEL_REVISION, trust_remote_code=True
        ).to("cpu")
        self.model.eval()

    def token_count(self, reference, claim):
        """Count the complete model input, including its prompt and claim."""
        prompt = self.model.prompt.format(text1=reference, text2=claim)
        return len(self.model.tokenzier(prompt, truncation=False)["input_ids"])

    def score(self, reference, claim):
        """Return the model's support score for one reference and claim."""
        return float(self.model.predict([(reference, claim)])[0].item())


def validate(reference, answer, scorer):
    """Return a verdict and model score for each answer sentence."""
    if not reference.strip() or not answer.strip():
        raise ValueError("The reference and answer must both contain text.")

    claims = split_sentences(answer)
    # Check every claim first, so an oversized input never produces partial results.
    for claim in claims:
        if scorer.token_count(reference, claim) > MAX_INPUT_TOKENS:
            raise ValueError(
                f"Reference and claim exceed the {MAX_INPUT_TOKENS}-token limit; "
                "use a shorter reference or claim."
            )

    results = []
    for claim in claims:
        score = scorer.score(reference, claim)
        passage = None
        passage_score = None
        if score >= THRESHOLD:
            # A sentence match is only a possible source; support can span sentences.
            candidates = [(scorer.score(sentence, claim), sentence) for sentence in split_sentences(reference)]
            best_score, best_sentence = max(candidates, key=lambda candidate: candidate[0])
            passage_score = best_score
            if best_score >= THRESHOLD:
                passage = best_sentence
        results.append({
            "claim": claim,
            "verdict": "supported" if score >= THRESHOLD else "not confirmed",
            "score": score,
            "reference_passage": passage,
            "passage_score": passage_score,
        })
    return results
