import json
import random
import copy
from pathlib import Path
from typing import List, Dict

RANDOM_SEED = 42
LETTERS = ["א", "ב", "ג", "ד", "ה", "ו", "ז"]


def build_prompt(question: Dict) -> str:
    """
    Builds the 'prompt' string from a question dict that has fields:
      - question: str
      - options: List[str]
    """
    parts = [f"שאלה: {question['question']}", "אפשרויות:"]
    options_str = [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(question["options"])]
    parts.append(" ".join(options_str))
    parts.append("בחר באות שמתאימה לתשובה הנכונה בלבד (למשל: א, ב, ג או ד).")
    return " ".join(parts)


def _load_questions(path: Path) -> List[Dict]:
    items: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return items


def generate_replacements(
    questions: List[Dict],
    all_options: List[str],
    num_replacements: int = 1,
) -> List[Dict]:
    """
    Generate new versions of questions by replacing `num_replacements`
    options per question from a global pool (all_options).

    Returns a list of full question dicts in the same schema as input, with:
      - updated options/options_map/prompt
      - updated correct_letter/correct_answer (derived from correct_index if present)
      - id suffixed to keep uniqueness
    """
    random.seed(RANDOM_SEED)
    out: List[Dict] = []

    for q in questions:
        # Basic sanity checks
        if not isinstance(q.get("options"), list) or not q.get("options"):
            continue
        if not q.get("question"):
            continue

        q_copy = copy.deepcopy(q)
        k = min(num_replacements, len(q_copy["options"]))
        if k <= 0:
            continue

        # Choose distinct indices to replace
        indices_to_replace = random.sample(range(len(q_copy["options"])), k)

        # Do replacements (avoid picking an option already present in this question)
        replacements_done = False
        for idx in indices_to_replace:
            replacement = random.choice(all_options)
            # avoid duplicates within this question
            tries = 0
            while (replacement in q_copy["options"]) and tries < 50:
                replacement = random.choice(all_options)
                tries += 1
            if replacement != q_copy["options"][idx]:
                replacements_done = True
            q_copy["options"][idx] = replacement

        if not replacements_done:
            continue

        # Rebuild options_map
        q_copy["options_map"] = {LETTERS[i]: opt for i, opt in enumerate(q_copy["options"])}

        # Update correct letter/answer if correct_index exists
        if "correct_index" in q_copy and isinstance(q_copy["correct_index"], int):
            ci = q_copy["correct_index"]
            if 0 <= ci < len(q_copy["options"]):
                q_copy["correct_answer"] = q_copy["options"][ci]
                q_copy["correct_letter"] = LETTERS[ci]

        # Rebuild prompt
        q_copy["prompt"] = build_prompt(q_copy)

        # Suffix ID for uniqueness
        base_id = q.get("id", "")
        q_copy["id"] = f"{base_id}_opt{num_replacements}"

        out.append(q_copy)

    return out


def process_options(
    input_path: Path,
    output_dir: Path,
    replacement_counts: List[int] = [1, 2, 3],
) -> Dict[str, object]:
    """
    Orchestrator-friendly entrypoint.

    - Reads questions from `input_path` (JSONL in your standard schema)
    - For each n in `replacement_counts`, generates a file:
        * questions_{n}option_replacement.jsonl
    - Writes into `output_dir`
    - Returns a stats dict with counts and written paths.
    """
    qs = _load_questions(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build a global pool of option texts
    all_options = list({opt for q in qs for opt in (q.get("options") or []) if isinstance(opt, str)})

    results: Dict[int, int] = {}
    paths: Dict[int, str] = {}

    for n in replacement_counts:
        generated = generate_replacements(qs, all_options, num_replacements=n)
        out_path = output_dir / f"questions_{n}option_replacement.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for item in generated:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Saved {len(generated)} questions to {out_path}")
        results[n] = len(generated)
        paths[n] = str(out_path)

    return {
        "ok": True,
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "counts": results,          # e.g., {1: 9066, 2: 9066, 3: 9066}
        "paths": paths,             # e.g., {1: ".../questions_1option_replacement.jsonl", ...}
    }


# Backward-compatible CLI usage (optional)
def main(input_path: str, output_dir: str) -> Dict[str, object]:
    return process_options(Path(input_path), Path(output_dir))


if __name__ == "__main__":
    # Reasonable defaults so this file can be run directly if needed
    repo_root = Path(__file__).resolve().parents[1]
    _input = repo_root / "data" / "original_questions" / "questions_no_duplicates.jsonl"
    _out   = repo_root / "data" / "generated_questions"
    process_options(_input, _out)
