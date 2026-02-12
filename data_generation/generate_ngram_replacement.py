import json
import re
import copy
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


def get_common_ngrams(
    file_path: Path,
    max_n: int = 3,
    threshold: int = 20,
    examples_per_ngram: int = 3,
) -> Dict[int, Dict[str, Dict[str, object]]]:
    """
    Extract frequent n-grams from questions in a JSONL file.

    Returns:
        { n: { "ngram": {"count": int, "examples": [str, ...]}, ... }, ... }
    """
    ngrams_data: Dict[int, Dict[str, Dict[str, object]]] = defaultdict(
        lambda: defaultdict(lambda: {"count": 0, "examples": []})
    )

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)

            # Prefer prompt (classic schema); extract between "שאלה:" and "אפשרויות:"
            prompt_text = data.get("prompt", "")
            match = re.search(r"שאלה:(.*?)אפשרויות:", prompt_text)
            if not match:
                # Fallback: if a plain 'question' field exists, use it
                question = (data.get("question") or "").strip()
                if not question:
                    continue
            else:
                question = match.group(1).strip()

            words = question.split()
            for n in range(2, max_n + 1):
                ngrams = zip(*[words[i:] for i in range(n)])
                for ng_tuple in ngrams:
                    ng = " ".join(ng_tuple)
                    entry = ngrams_data[n][ng]
                    entry["count"] = int(entry["count"]) + 1
                    if len(entry["examples"]) < examples_per_ngram:
                        entry["examples"].append(question)

    # Filter by threshold and sort by count desc
    results: Dict[int, Dict[str, Dict[str, object]]] = {}
    for n, ngram_dict in ngrams_data.items():
        filtered = {ng: d for ng, d in ngram_dict.items() if int(d["count"]) >= threshold}
        if filtered:
            results[n] = dict(
                sorted(filtered.items(), key=lambda x: int(x[1]["count"]), reverse=True)
            )
    return results


def generate_new_questions(
    file_path: Path,
    output_path_full: Path,
    replacement_map: Dict[str, List[str]],
) -> int:
    """
    Create new questions by replacing phrases based on replacement_map.
    Writes a JSONL with the same schema as input (id/prompt/etc).
    Returns number of items written.
    """
    new_questions_full: List[Dict] = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            prompt_text = data.get("prompt", "")
            original_id = data.get("id")

            # split prompt into prefix, question, suffix
            match = re.search(r"(שאלה:)(.*?)(אפשרויות:.*)", prompt_text)
            if not match:
                # If not classic prompt format, skip (ngram replacement assumes a question span)
                continue
            prefix, question, suffix = match.groups()
            question = question.strip()

            # apply replacements iteratively
            questions_to_add = [question]
            for ng, replacements in replacement_map.items():
                next_batch: List[str] = []
                for q in questions_to_add:
                    matches = list(re.finditer(re.escape(ng), q))
                    if not matches:
                        next_batch.append(q)
                        continue
                    # for each replacement, replace all occurrences independently
                    for rep in replacements:
                        new_q = q
                        for m in reversed(matches):
                            start, end = m.span()
                            new_q = new_q[:start] + rep + new_q[end:]
                        next_batch.append(new_q)
                questions_to_add = next_batch

            # add modified variants to output
            for idx, new_q in enumerate(questions_to_add):
                if new_q != question:
                    new_entry = copy.deepcopy(data)
                    new_entry["prompt"] = f"{prefix} {new_q} {suffix}"
                    new_entry["id"] = f"{original_id}_{idx}"
                    new_questions_full.append(new_entry)

    output_path_full.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path_full, "w", encoding="utf-8") as out_f:
        for q in new_questions_full:
            out_f.write(json.dumps(q, ensure_ascii=False) + "\n")
    return len(new_questions_full)


def default_replacement_map() -> Dict[str, List[str]]:
    """Centralize the Hebrew phrase replacements."""
    return {
        "באיזה אופן": ["באיזו דרך", "כיצד", "איך"],
        "האם מותר": ["האם יש היתר"],
        "מה המקור": ["מה הראיה"],
        "מה דין": ["מה הפסיקה לגבי", "מה קובעת ההלכה לגבי"],
        "מה דינו": ["מה הפסיקה לגביו", "מה קובעת ההלכה לגביו"],
        "באיזה מקרה": ["באילו נסיבות", "באיזה מצב"],
        "על איזה": ["לגבי איזה"],
        "האם יש": ["האם קיים"],
        "האם ניתן": ["האם אפשר", "האם מותר"],
        "במה נחלקו": ["באיזה עניין נבדלו דעות"],
        "מהו המקרה": ["מהו המצב"],
        "מה מלמד": ["מה משמעות", "מה ניתן ללמוד מ"],
        "מה הדין": ["מה קובעת ההלכה", "מה הפסיקה"],
        "כיצד ניתן": ["איך אפשר", "מהי הדרך", "באיזו דרך אפשר"],
        "מה למד": ["מה הסיק"],
        "מה הטעם": ["מה הסיבה"],
        "מה ההבדל בין": ["מהי ההבחנה בין"],
        "מה המכנה המשותף": ["מהו הקשר"],
        "מה למדה הגמרא": ["מה הסיקה הגמרא"],
        "מה דינה של": ["מה קובעת ההלכה לגבי", "מה הפסיקה לגבי"],
        "מה טעמו של": ["מה הסיבה של"],
        "על מה נאמר": ["לגבי מה נכתב"],
        "מדוע יש צורך": ["למה נדרש"],
        "על סמך מה": ["לפי מה"],
        "כיצד פסקה הגמרא": ["מה ההכרעה בגמרא"],
    }


def process_ngrams(
    input_path: Path,
    output_dir: Path,
    max_n: int = 3,
    threshold: int = 20,
    examples_per_ngram: int = 3,
    replacement_map: Optional[Dict[str, List[str]]] = None,
    preview_top: int = 50,
) -> Dict[str, object]:
    """
    Orchestrator-friendly entrypoint.

    - Reads questions from `input_path`
    - Finds frequent n-grams
    - Generates replacements using `replacement_map`
    - Writes `questions_ngram_replacement.jsonl` to `output_dir`
    - Returns stats + output path
    """
    if replacement_map is None:
        replacement_map = default_replacement_map()

    # 1) Extract frequent n-grams
    results = get_common_ngrams(
        file_path=input_path,
        max_n=max_n,
        threshold=threshold,
        examples_per_ngram=examples_per_ngram,
    )

    # Optional: console preview
    for n, ngrams in results.items():
        print(f"\nTop {n}-grams:")
        for ng, data in list(ngrams.items())[:preview_top]:
            print(f"{ng} → {data['count']} times")
            for ex in data["examples"]:
                print(f"   Example: {ex}")

    # 2) Generate replacements
    out_path = output_dir / "questions_ngram_replacement.jsonl"
    written = generate_new_questions(
        file_path=input_path,
        output_path_full=out_path,
        replacement_map=replacement_map,
    )

    print(f"\nFull questions saved to {out_path}")
    return {
        "ok": True,
        "input_path": str(input_path),
        "output_path": str(out_path),
        "written": written,
        "ngram_summary": {
            str(n): {k: v["count"] for k, v in d.items()} for n, d in results.items()
        },
        "params": {
            "max_n": max_n,
            "threshold": threshold,
            "examples_per_ngram": examples_per_ngram,
        },
    }


# --- NEW: public main(...) expected by your orchestrator ---
def main(
    input_path: str,
    output_dir: str,
    max_n: int = 3,
    threshold: int = 20,
    examples_per_ngram: int = 3,
    replacement_map: Optional[Dict[str, List[str]]] = None,
    preview_top: int = 50,
) -> Dict[str, object]:
    """
    Thin wrapper that adapts string paths to Path objects and calls process_ngrams().
    """
    return process_ngrams(
        input_path=Path(input_path),
        output_dir=Path(output_dir),
        max_n=max_n,
        threshold=threshold,
        examples_per_ngram=examples_per_ngram,
        replacement_map=replacement_map,
        preview_top=preview_top,
    )


if __name__ == "__main__":
    # Sensible defaults so you can also run this file directly.
    repo_root = Path(__file__).resolve().parents[1]
    default_input = repo_root / "data" / "original_questions" / "questions_no_duplicates.jsonl"
    default_output_dir = repo_root / "data" / "generated_questions"
    default_output_dir.mkdir(parents=True, exist_ok=True)

    main(
        input_path=str(default_input),
        output_dir=str(default_output_dir),
        max_n=3,
        threshold=20,
        examples_per_ngram=3,
        replacement_map=None,
        preview_top=50,
    )
