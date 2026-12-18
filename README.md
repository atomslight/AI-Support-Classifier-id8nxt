# Grounded or not

This small command-line checker compares an AI answer with a policy. It treats each answer sentence as a claim and uses a local classifier to estimate whether the policy supports it. The answer is supplied by the user; the program does not generate it.

## Setup

Install Python and the dependencies (a virtual environment is recommended):

```bash
python -m pip install -r requirements.txt
```

Run the three included examples with one command:

```bash
python main.py --examples
```

The first run downloads [HHEM-2.1-Open](https://huggingface.co/vectara/hallucination_evaluation_model) and its tokenizer from Hugging Face. Later runs use the local cache. No paid API or API key is required. The model runs on the CPU. Model loading uses the model author's custom code, pinned to a specific revision.

To check your own answer, save your policy as a UTF-8 text file and run:

```bash
python main.py policy.txt
```

Paste the answer on one line when prompted, then press Enter once. The answer can contain multiple sentences.

Run the fast tests with:

```bash
python -m unittest discover -s tests -v
```

The fast tests use a fake scorer to check the program's behavior without a model download. To also run the real-model tests, set `RUN_MODEL_TESTS=1` and run the same test command. In PowerShell:

```powershell
$env:RUN_MODEL_TESTS = "1"
python -m unittest discover -s tests -v
```

The real-model tests cover the examples, a paraphrase, a changed number, negation, and two claims in one sentence. Passing these examples does not establish general accuracy. The example command also runs the real model and prints its actual scores.

## How it works

1. Split the answer on sentence-ending punctuation.
2. Compare each sentence and the complete reference with HHEM.
3. Show the sentence, model score, and verdict. A score of 0.5 or above is labeled **supported**; a lower score is **not confirmed**.
4. For a supported claim, score each reference sentence separately. Show the best passage score and the passage itself if its score reaches the same cutoff; otherwise show "No matching passage found". The heading shows the reference file name. Passage matching is not run for unconfirmed claims.

The score is a model output, not a verified probability. The 0.5 cutoff is a chosen starting point, not proof of correctness. **Not confirmed** means the checker did not find enough support; it does not mean the claim is false.

## Limits and next step

- The classifier can misjudge paraphrases, numbers, or negation. In a local test, a negated claim scored 0.488, just below the 0.5 cutoff; small score changes could change its verdict. It is designed primarily for English.
- One sentence can contain multiple claims; this version evaluates that sentence as one unit.
- To avoid silently cutting off the reference, each full model input is limited to 512 tokens, including the prompt and claim. This is a conservative application limit, not a documented hard limit of HHEM. Long inputs are rejected with an explanation.
- Only UTF-8 TXT files are supported. The possible reference passage is selected by the model and may not actually support the claim. It can be missing when support spans multiple sentences.

With more time, I would improve claim splitting so that separate statements within one sentence receive separate verdicts. PDF/DOCX extraction could follow.
