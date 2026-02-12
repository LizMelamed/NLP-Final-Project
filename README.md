# The dAIly Page: Talmudic QA Benchmark

**A curated and augmented dataset for evaluating LLMs on authentic Talmudic multiple‑choice questions.**

This repository accompanies our report, *The dAIly Page*, and provides the data pipeline and evaluation code used to measure model performance on Hebrew/Aramaic religious‑legal reasoning tasks.

---

## Project Summary

Large language models perform strongly on broad benchmarks, but their capabilities in specialized religious and cultural domains are less understood. We evaluate LLMs on authentic Talmudic questions sourced from real educational materials and find substantial performance gaps: the best model we tested (GPT‑4o mini) achieves **36.6% accuracy** while reporting **82.6% confidence**, indicating overconfidence in this domain.

The Talmud is a foundational corpus of Jewish law and ethics. Its language (Hebrew/Aramaic), interpretive style, and historical depth create unique reasoning challenges distinct from contemporary discourse. Our benchmark aims to quantify these challenges and provide a scalable evaluation framework.

---

## Dataset Construction

### Source Collection
- **9,066** authentic multiple‑choice questions were collected from approved educational materials.
- The pipeline normalizes Hebrew text and verifies correct answers via ID matching.

### Difficulty Labeling
We classify difficulty with a weighted heuristic:
- Question length (25%)
- Option length (20%)
- Rare Hebrew word ratio (25%)
- Option similarity (20%)
- Negation presence (10%)

Scores are bucketed into **Easy / Medium / Hard** categories.

---

## Dataset Augmentation

### Rule‑Based Augmentation
We generate ~50,000 additional questions via:
- Lexical substitution
- Negation injection
- Answer permutation (label‑preserving)

### LLM‑Based Augmentation (PFQS)
We adapt PFQS (Li & Zhang, 2024):
- GPT‑4o: concept extraction
- GPT‑4.1‑nano: difficulty judge

From 150 seed questions across **Shabbat**, **Berakhot**, and **Nedarim**, we iteratively refined sources to balance difficulty and answerability. Direct Talmud text was too complex; general‑purpose encyclopedic sources were too shallow or too dense. The final pipeline uses a curated, validated corpus aligned with the target difficulty.

This approach scales indefinitely across all 63 tractates as long as validated source materials are available.

---

## Validation

We enforce strict model separation between generation and evaluation to reduce leakage.

- **Rule‑based augmentation**: 2/100 samples had minor phrasing issues, but remained correct.
- **LLM‑generated augmentation**: 4/80 samples had incorrect labels and were removed.

The final dataset combines authentic questions, validated augmentations, and verified LLM‑generated content.

---

## Evaluation Methodology

We follow the SimpleQA framework (Wei et al., 2024):
- Parse model responses to extract answer and confidence
- Classify responses as **correct**, **incorrect**, or **not attempted**
- Compute:
  - **Overall Correct**
  - **Correct Given Attempted**
  - **F‑Score** (harmonic mean of the above)

---

## Repository Structure

```
data/
  original_questions/                # Base datasets
  generated_questions/               # Outputs from classic generators
  generated_questions_weighted/      # Weighted difficulty-normalized files
  examples.jsonl                     # Final mixed dataset (deliverable)

data_generation/                     # Dataset creator modules
  generate_ngram_replacement.py
  generate_negation.py
  generate_options_replacement.py
  weighting.py
  generate_questions.py

res/                                 # Raw model responses (per run)
evaluations/                         # Evaluation results + summaries
figures/                             # Evaluation figures
utils/                               # Helper scripts

collect_model_responses.py           # Send prompts to models & save responses
evaluation.py                        # Eval functions
generate_data.py                     # Dataset pipeline
run_eval.py                          # One-call evaluation runner
environment.yml                      # Conda environment file
```

---

## Quickstart

```bash
# 1. Generate the dataset
python generate_data.py

# 2. Run complete evaluation on all models
python run_eval.py --gt data/examples.jsonl --models openai gemini anthropic --secrets secrets.json
```

---

## Setup

### Requirements
- Python 3.9+
- API keys for OpenAI, Google Gemini, and Anthropic

### Install
```bash
pip install -r requirements.txt
# OR
conda env create -f environment.yml
conda activate nlp_project
```

### API Keys
Create a `secrets.json` in the project root:

```json
{
  "OPENAI_API_KEY": "sk-...",
  "GEMINI_API_KEY": "AIza...",
  "ANTHROPIC_API_KEY": "sk-ant-..."
}
```

---

## Outputs

Evaluations are saved in `evaluations/` as both detailed and summary JSON files:

```
evaluations/
  openai_gpt-4o-mini_YYYYMMDD_HHMMSS_evaluation.json
  openai_gpt-4o-mini_YYYYMMDD_HHMMSS_evaluation_summary.json
```

Figures are stored in `figures/`.

---

## Notes for Sharing

- Do not commit `secrets.json` or API keys.

---

