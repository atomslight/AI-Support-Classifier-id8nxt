# Grounded or not

This small command-line checker compares an AI answer with a policy. It treats each answer sentence as a claim and combines a local classifier with deterministic word matching. The answer is supplied by the user; the program does not generate it.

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

To compare the original model-only verdicts with the hybrid on the labeled examples, run:

```bash
python evaluate.py
```

The report counts unsupported claims marked supported, supported claims not marked supported (including review), review cases, and passage errors for a few annotated cases.

## How it works

1. Split the answer on sentence-ending punctuation.
2. Compare each claim with the complete reference using HHEM. Select a candidate reference sentence using cosine similarity over word counts. This word similarity checks wording, not meaning.
3. When the wording is comparable, calculate a combined score: `0.7 × model score + 0.3 × word similarity`. The weights are starting values: 0.5, 0.7, and 0.9 model weights performed equally on the eight development cases, so this is not a calibrated optimum.
4. Check the candidate sentence for possible negation or number mismatches. When the signals disagree, the candidate is weak, or no candidate passes the passage score cutoff, show **needs review** rather than approve the claim. A low model score is **not confirmed** unless the word score disagrees.
5. Show the scores, a short reason, and the possible passage when it passes the separate passage score cutoff. The heading shows the reference file name.

The scores are not verified probabilities. The 0.5 cutoff and 0.35 minimum word similarity are starting values, not proof of correctness. **Not confirmed** means the checker did not find enough support; it does not mean the claim is false. **Needs review** means a person should check the claim and reference.

## Small evaluation

With the included model and weights, the eight comparison cases included the reported Tumblr failure: model-only falsely supported one claim, while the hybrid sent it to review. The hybrid also sent a supported Tumblr paraphrase to review and missed a double-negative paraphrase. Model-only missed one supported claim; the hybrid missed two, counting review as missed.

On six separate holdout cases, both approaches had zero false supported verdicts and zero missed supported claims. These small, hand-written sets do not establish general accuracy. The comparison cases were inspected while developing the checker, and passage correctness is checked only for the few cases explicitly annotated in the data.

## Limits and next step

- The classifier can misjudge paraphrases, numbers, or negation. The deterministic rules can also flag harmless differences or miss complex wording and number formats. It is designed primarily for English.
- One sentence can contain multiple claims; this version evaluates that sentence as one unit.
- To avoid silently cutting off the reference, each full model input is limited to 512 tokens, including the prompt and claim. This is a conservative application limit, not a documented hard limit of HHEM. Long inputs are rejected with an explanation.
- Only UTF-8 TXT files are supported. The possible reference passage is selected by the model and may not actually support the claim. It can be missing when support spans multiple sentences.

With more time, I would improve claim splitting so that separate statements within one sentence receive separate verdicts. PDF/DOCX extraction could follow.
