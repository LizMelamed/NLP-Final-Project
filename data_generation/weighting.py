import json
from pathlib import Path
from typing import Dict, List, Tuple


def compute_weighted_score(base_score: float, q_type: str, switches: int = 0) -> float:
    """
    Compute weighted difficulty score based on question type.
    q_type: "original", "ngram", "options1", "options2", "options3",
            "negative_high", "negative_medium"
    switches: number of option replacements (used for 'options*')
    """
    if q_type in ("original", "ngram"):
        weighted = base_score
    elif q_type.startswith("options"):
        # optionsN → bump baseline, penalize more switches
        weighted = base_score + 0.25 - (switches * 0.15)
    elif q_type == "negative_high":
        weighted = base_score + 0.25
    elif q_type == "negative_medium":
        weighted = base_score + 0.15
    else:
        weighted = base_score
    return weighted


def _load_jsonl(path: Path) -> List[dict]:
    items: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return items


def _normalize_all_files(all_files_questions: List[Tuple[Path, List[dict]]]) -> None:
    """
    In-place normalization of metadata.final_difficulty_score to [0,1]
    across ALL questions from ALL files.
    """
    all_scores = [
        q.get("metadata", {}).get("final_difficulty_score", 0.0)
        for _, qs in all_files_questions for q in qs
    ]
    if not all_scores:
        return
    mn = min(all_scores)
    mx = max(all_scores)
    rng = (mx - mn) if mx > mn else 1.0

    for _, qs in all_files_questions:
        for q in qs:
            meta = q.setdefault("metadata", {})
            w = meta.get("final_difficulty_score", 0.0)
            meta["final_difficulty_score"] = (w - mn) / rng


def process_weighting(
    files_to_types: Dict[Path, str],
    output_dir: Path,
    base_score_fallback: float = 0.5,
) -> Dict[str, object]:
    """
    Orchestrator-friendly entrypoint.

    Args
    ----
    files_to_types: dict mapping input Path -> type string
        Types allowed: "original", "ngram", "options1", "options2", "options3",
                       "negative_high", "negative_medium"
    output_dir: Path where weighted files will be written
    base_score_fallback: used if a row has no metadata.difficulty_score

    Returns
    -------
    dict with summary counts and written file paths
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded: List[Tuple[Path, List[dict]]] = []
    missing: List[str] = []

    # 1) Load each file and compute pre-normalized weighted scores
    for in_path, q_type in files_to_types.items():
        in_path = Path(in_path)
        if not in_path.exists():
            missing.append(str(in_path))
            continue

        qs = _load_jsonl(in_path)
        # derive switch count for options*
        switches = 0
        if q_type.startswith("options"):
            # "options2" → 2
            try:
                switches = int(q_type.replace("options", ""))
            except ValueError:
                switches = 0

        for q in qs:
            meta = q.setdefault("metadata", {})
            base = meta.get("difficulty_score", base_score_fallback)
            meta["final_difficulty_score"] = compute_weighted_score(base, q_type, switches)

        loaded.append((in_path, qs))

    # 2) Normalize across ALL questions
    _normalize_all_files(loaded)

    # 3) Write each file to output_dir with *_weighted.jsonl suffix
    written: Dict[str, str] = {}
    counts: Dict[str, int] = {}
    for in_path, qs in loaded:
        base_name = in_path.name.replace(".jsonl", "_weighted.jsonl")
        out_path = output_dir / base_name
        with open(out_path, "w", encoding="utf-8") as f:
            for q in qs:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        written[in_path.name] = str(out_path)
        counts[in_path.name] = len(qs)

    return {
        "ok": True,
        "written": written,   # { input_name: output_path }
        "counts": counts,     # { input_name: count }
        "missing": missing,   # [paths that didn't exist]
    }


# Optional thin wrapper so generate_data.py can call weighting.main(...)
def main(
    input_mapping: Dict[str, str],
    output_dir: str,
    base_score_fallback: float = 0.5,
) -> Dict[str, object]:
    """
    Backward/ergonomic wrapper.

    input_mapping example:
        {
          "original": "data/original_questions/questions_no_duplicates.jsonl",
          "ngram": "data/generated_questions/questions_ngram_replacement.jsonl",
          "options1": "data/generated_questions/questions_1option_replacement.jsonl",
          "options2": "data/generated_questions/questions_2option_replacement.jsonl",
          "options3": "data/generated_questions/questions_3option_replacement.jsonl",
          "negative_high": "data/generated_questions/questions_negations_high.jsonl",
          "negative_medium": "data/generated_questions/questions_negations_medium.jsonl",
        }
    """
    files_to_types: Dict[Path, str] = {}
    for t, p in input_mapping.items():
        if not p:
            continue
        files_to_types[Path(p)] = t

    return process_weighting(
        files_to_types=files_to_types,
        output_dir=Path(output_dir),
        base_score_fallback=base_score_fallback,
    )


if __name__ == "__main__":
    print(
        "This module is orchestration-driven. "
        "Call main(input_mapping=..., output_dir=...) or process_weighting(...) from generate_data.py."
    )
