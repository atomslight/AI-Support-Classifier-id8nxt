"""Check whether each sentence in an answer is supported by a reference."""

from collections import Counter
import math
import re

MODEL_NAME = "vectara/hallucination_evaluation_model"
# Pin the model code and weights so an upstream change cannot alter the checker.
MODEL_REVISION = "de9a5e6"
MAX_INPUT_TOKENS = 512  # Our conservative limit, not a documented HHEM hard limit.
THRESHOLD = 0.5  # A starting cutoff, not a guarantee of correctness.
MODEL_WEIGHT = 0.7
WORD_WEIGHT = 0.3
NEGATIONS = {"not", "no", "never", "cannot", "cant", "wont", "dont", "doesnt", "isnt", "arent"}
COMMON_WORDS = {"a", "an", "the", "is", "are", "was", "were", "to", "of", "for", "in", "on", "and", "or", "at", "by", "with", "can", "do", "does", "your", "their", "you", "we", "our", "that", "this", "as", "be"}


def split_sentences(text):
    """Treat each sentence as one claim; a sentence may contain several claims."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def words(text):
    """Collect meaningful words, leaving negation for a separate check."""
    tokens = re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))
    return Counter(token for token in tokens if token not in COMMON_WORDS and token not in NEGATIONS)


def cosine_similarity(first, second):
    """Compare word-count vectors; similar wording scores closer to one."""
    left, right = words(first), words(second)
    numerator = sum(count * right[word] for word, count in left.items())
    denominator = math.sqrt(sum(count * count for count in left.values())) * math.sqrt(sum(count * count for count in right.values()))
    return numerator / denominator if denominator else 0.0


def mismatch_warnings(passage, claim):
    """Flag possible number or negation differences in a similar passage."""
    passage_words, claim_words = words(passage), words(claim)
    # shortcut: compare whole sentences, so unrelated clauses can cause false warnings.
    if len(set(passage_words) & set(claim_words)) < 2:
        return []
    passage_tokens = set(re.findall(r"[a-z0-9]+", passage.lower().replace("'", "")))
    claim_tokens = set(re.findall(r"[a-z0-9]+", claim.lower().replace("'", "")))
    warnings = []
    if bool(passage_tokens & NEGATIONS) != bool(claim_tokens & NEGATIONS):
        warnings.append("possible negation mismatch")
    passage_numbers = {word for word in passage_tokens if word.isdigit()}
    claim_numbers = {word for word in claim_tokens if word.isdigit()}
    if passage_numbers and claim_numbers and passage_numbers != claim_numbers:
        warnings.append("possible number mismatch")
    return warnings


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
        sentences = split_sentences(reference)
        word_score, candidate = max(
            ((cosine_similarity(sentence, claim), sentence) for sentence in sentences),
            key=lambda pair: pair[0],
        )
        # Word overlap is not evidence by itself; a weak match is unknown.
        comparable = word_score >= 0.35 and len(set(words(candidate)) & set(words(claim))) >= 2
        warnings = mismatch_warnings(candidate, claim) if comparable else []
        combined = MODEL_WEIGHT * score + WORD_WEIGHT * word_score if comparable else None
        passage = None
        passage_score = None
        if score >= THRESHOLD:
            passage_score = scorer.score(candidate, claim) if comparable else None
            if passage_score is not None and passage_score >= THRESHOLD:
                passage = candidate

        if score >= THRESHOLD and (warnings or combined is None or combined < THRESHOLD or passage is None):
            verdict = "needs review"
            reason = ", ".join(warnings) if warnings else "no strong matching passage or word match"
        elif score < THRESHOLD and combined is not None and combined >= THRESHOLD:
            verdict = "needs review"
            reason = ", ".join(warnings) if warnings else "model and word scores disagree"
        elif score >= THRESHOLD:
            verdict = "supported"
            reason = "model and word scores meet the cutoff"
        else:
            verdict = "not confirmed"
            reason = "model score is below the cutoff"
        results.append({
            "claim": claim,
            "verdict": verdict,
            "score": score,
            "word_score": word_score if comparable else None,
            "combined_score": combined,
            "reason": reason,
            "reference_passage": passage,
            "passage_score": passage_score,
        })
    return results
