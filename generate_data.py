import sys
import json
import random
import re
from pathlib import Path
from typing import Optional, Tuple, List, Dict

RANDOM_SEED = 42

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ORIG_DIR = DATA_DIR / "original_questions"
POOL_DIR = DATA_DIR / "generated_questions"        # all creators write here
WEIGHTED_DIR = DATA_DIR / "generated_questions_weighted"

POOL_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTED_DIR.mkdir(parents=True, exist_ok=True)

# Ensure we can import the creators package
DATA_GEN_DIR = BASE_DIR / "data_generation"
if str(DATA_GEN_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_GEN_DIR))

try:
    from data_generation import (
        generate_ngram_replacement,  
        generate_negation,              
        generate_options_replacement,   
        weighting,                      
        generate_questions,             
    )
except Exception:
    # Path-based fallback
    import generate_ngram_replacement           # type: ignore
    import generate_negation                    # type: ignore
    import generate_options_replacement         # type: ignore
    import weighting                            # type: ignore
    import generate_questions                   # type: ignore


def _iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                yield json.loads(ln)

def _save_jsonl(objs: List[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for obj in objs:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

_q_re = re.compile(r"שאלה:(.*?)אפשרויות:", re.DOTALL)

def _extract_question_from_prompt(prompt: str) -> str:
    m = _q_re.search(prompt or "")
    return m.group(1).strip() if m else ""

def _normalized_q(obj: dict) -> str:
    """
    Normalize text used for dedupe.
    Prefer explicit 'question'; if missing, parse from 'prompt'.
    """
    q = (obj.get("question") or "").strip()
    if not q:
        q = _extract_question_from_prompt(obj.get("prompt", ""))
    q = re.sub(r"\s+", " ", q)
    return q

def _add_unique_from_iter(items: List[dict], want: int, seen: set, bucket: list) -> int:
    added = 0
    for obj in items:
        qtext = _normalized_q(obj)
        if not qtext or qtext in seen:
            continue
        seen.add(qtext)
        bucket.append(obj)
        added += 1
        if added >= want:
            break
    return added


def process_negations(
    input_path: Path,
    out_dir: Path,
    high_threshold: float = 0.6,
    medium_threshold: float = 0.4,
) -> Dict[str, Path]:
    """
    Run negation creator and return the two output paths.
    """
    out_high = out_dir / "questions_negations_high.jsonl"
    out_med  = out_dir / "questions_negations_medium.jsonl"

    # generate_negation.main writes directly to the destinations we pass it
    generate_negation.main(
        input_path=str(input_path),
        out_high_path=str(out_high),
        out_med_path=str(out_med),
        high_threshold=high_threshold,
        medium_threshold=medium_threshold,
    )

    print(f"[OK] Negation (high>={high_threshold}) → {out_high} ({sum(1 for _ in _iter_jsonl(out_high))})")
    print(f"[OK] Negation (med>={medium_threshold}) → {out_med} ({sum(1 for _ in _iter_jsonl(out_med))})")

    return {"high": out_high, "medium": out_med}


def run_all_creators() -> List[Path]:
    """
    Run n-gram, negation, and options generators; return the paths
    of all produced JSONL files we want to mix from.
    Everything goes under data/generated_questions.
    """
    input_jsonl = ORIG_DIR / "questions_no_duplicates.jsonl"
    if not input_jsonl.exists():
        raise FileNotFoundError(f"Missing input: {input_jsonl}")

    # 1) N-gram replacement
    print("\n[INFO] Running generator: ngram")
    generate_ngram_replacement.process_ngrams(
        input_path=input_jsonl,
        output_dir=POOL_DIR,
        threshold=20,
        max_n=3,
        examples_per_ngram=3,
    )
    ngram_path = POOL_DIR / "questions_ngram_replacement.jsonl"

    # 2) Negations
    print("\n[INFO] Running generator: negation")
    neg_paths = process_negations(
        input_path=input_jsonl,
        out_dir=POOL_DIR,
        high_threshold=0.6,
        medium_threshold=0.4,
    )
    neg_high = neg_paths.get("high")
    neg_med  = neg_paths.get("medium")

    # 3) Options replacement
    print("\n[INFO] Running generator: options_replacement")
    generate_options_replacement.process_options(
        input_path=input_jsonl,
        output_dir=POOL_DIR,
        replacement_counts=[1, 2, 3],
    )
    opt1 = POOL_DIR / "questions_1option_replacement.jsonl"
    opt2 = POOL_DIR / "questions_2option_replacement.jsonl"
    opt3 = POOL_DIR / "questions_3option_replacement.jsonl"

    # 4) (Optional) weighting – write weighted copies (doesn't affect mixing)
    files_to_types = {
        input_jsonl: "original",
        ngram_path: "ngram",
        opt1: "options1",
        opt2: "options2",
        opt3: "options3",
    }
    if neg_high: files_to_types[neg_high] = "negative_high"
    if neg_med:  files_to_types[neg_med]  = "negative_medium"

    try:
        weighting.process_weighting(files_to_types=files_to_types, output_dir=WEIGHTED_DIR)
    except Exception as e:
        print(f"[WARN] weighting step skipped: {e}")

    sources = []
    if ngram_path.exists(): sources.append(ngram_path)
    if opt1.exists(): sources.append(opt1)
    if opt2.exists(): sources.append(opt2)
    if opt3.exists(): sources.append(opt3)
    if neg_high and Path(neg_high).exists(): sources.append(Path(neg_high))
    if neg_med and Path(neg_med).exists(): sources.append(Path(neg_med))

    if not sources:
        print("[WARN] No classic sources were created.")
    return sources


def run_generate_questions_pipeline(
    input_file: Path,
    target_count: int = 150,
    wikipedia_only: bool = False,
) -> Optional[Tuple[list, dict]]:
    """
    Wrapper around data_generation/generate_questions.py
    Returns (generated_questions, statistics) or None if input missing.
    """
    if not input_file or not input_file.exists():
        print(f"[ERR] Input file not found: {input_file}")
        return None

    questions = generate_questions.load_questions_from_file(str(input_file))
    if not questions:
        print(f"[ERR] No questions loaded from: {input_file}")
        return None

    generated, stats = generate_questions.run_wikipedia_generation_pipeline(
        input_questions=questions,
        target_count=target_count,
        wikipedia_only=wikipedia_only,
    )
    return generated, stats

def _llm_objects_to_standard_dicts(generated: List[object]) -> List[dict]:
    """
    Convert the LLM's GeneratedQuestion objects (or dicts) into the
    standard schema used by classic sources so they can be mixed
    directly into examples.jsonl.
    """
    out: List[dict] = []
    for q in generated:
        # If already a dict in final shape, try to pass it through
        if isinstance(q, dict) and "question" in q and "options_map" in q:
            out.append(q)
            continue

        question_text = getattr(q, "question_text", None)
        options = getattr(q, "options", None)
        correct_index = getattr(q, "correct_index", None)
        correct_answer = getattr(q, "correct_answer", None)
        correct_letter = getattr(q, "correct_letter", None)
        options_mapping = getattr(q, "options_mapping", None)
        difficulty_score = getattr(q, "difficulty_score", None)
        difficulty_level = getattr(q, "difficulty_level", None)
        metadata = getattr(q, "metadata", {}) or {}
        formatted_prompt = getattr(q, "formatted_prompt", None)

        if not question_text or not options or correct_index is None or not options_mapping:
            # As a very last fallback, if q is a dict with similar keys:
            if isinstance(q, dict) and "question_text" in q and "options" in q and "options_mapping" in q:
                question_text = q["question_text"]
                options = q["options"]
                options_mapping = q["options_mapping"]
                correct_index = q.get("correct_index", 0)
                correct_letter = q.get("correct_letter", ["א","ב","ג","ד"][correct_index])
                correct_answer = options[correct_index]
                difficulty_score = q.get("difficulty_score", 0.5)
                difficulty_level = q.get("difficulty_level", 2)
                metadata = q.get("metadata", {})
                formatted_prompt = q.get("formatted_prompt")
            else:
                continue  # skip malformed

        std = {
            "id": metadata.get("id", 0),
            "metadata": {
                "difficulty": difficulty_level,
                "difficulty_score": round(difficulty_score or 0.5, 3),
                "masechet": metadata.get("masechet", ""),
                "daf": metadata.get("daf", ""),
                "target_difficulty": metadata.get("target_difficulty", ""),
                "actual_difficulty": metadata.get("actual_difficulty", ""),
                "temperature_used": metadata.get("temperature_used", ""),
                "concept": metadata.get("concept", ""),
                "question_type": metadata.get("question_type", ""),
            },
            "question": question_text,
            "options": options,
            "options_map": options_mapping,
            "correct_index": correct_index,
            "correct_letter": correct_letter,
            "correct_answer": correct_answer,
            "prompt": formatted_prompt or (
                f"שאלה: {question_text} אפשרויות: " +
                " ".join([f"{k}. {v}" for k, v in options_mapping.items()]) +
                " בחר באות שמתאימה לתשובה הנכונה בלבד (למשל: א, ב, ג או ד)."
            ),
        }
        out.append(std)
    return out


def generate_examples(
    total: int = 150,
    output_file: str = "data/examples.jsonl",
    llm_mix: float = 1.0,   
):
    """
    Run all creators, sample a balanced mix, and dedupe ON THE FLY so the final file
    has exactly `total` UNIQUE questions (or as many as available).
    Sources:
      - n-gram replacement
      - negation (high + medium)
      - options replacement (1,2,3)
      - LLM-based generation (optional quota) ← now converted into standard schema and MIXED
    """

    random.seed(RANDOM_SEED)
    out_path = BASE_DIR / output_file
    out_path.parent.mkdir(parents=True, exist_ok=True)

    file_sources = run_all_creators()

    num_sources = len(file_sources) + 1  # +1 for LLM
    if num_sources <= 0:
        print("[ERR] No sources available.")
        return

    per_source = max(1, total // num_sources)

    collected: List[dict] = []
    seen: set = set()

    random.shuffle(file_sources)
    for p in file_sources:
        if not p.exists():
            print(f"[WARN] Expected output not found: {p}")
            continue
        all_items = list(_iter_jsonl(p))
        random.shuffle(all_items)
        got = _add_unique_from_iter(all_items, per_source, seen, collected)
        print(f"[OK] {p.name}: added {got} (target ~{per_source})")

    llm_quota = int(per_source * llm_mix)
    focused_sample = ORIG_DIR / "focused_sample.jsonl"
    if focused_sample.exists() and llm_quota > 0:
        llm = run_generate_questions_pipeline(
            input_file=focused_sample,
            target_count=llm_quota,
            wikipedia_only=True,
        )
        if llm:
            generated, _stats = llm
            # Convert LLM objects → standard schema
            llm_dicts = _llm_objects_to_standard_dicts(generated)
            random.shuffle(llm_dicts)
            got = _add_unique_from_iter(llm_dicts, llm_quota, seen, collected)
            print(f"[OK] LLM-based: added {got} (target ~{llm_quota})")
    else:
        print("[WARN] LLM-based step skipped (no focused_sample or zero quota)")

    deficit = total - len(collected)
    if deficit > 0:
        print(f"[INFO] Deficit after first pass: {deficit}. Topping up from all sources.")
        pooled: List[Tuple[Path, List[dict]]] = []
        for p in file_sources:
            if not p.exists():
                continue
            rest = [obj for obj in _iter_jsonl(p) if _normalized_q(obj) not in seen]
            random.shuffle(rest)
            if rest:
                pooled.append((p, rest))

        idx = 0
        while deficit > 0 and pooled:
            src_path, items = pooled[idx]
            if not items:
                pooled.pop(idx)
                if not pooled:
                    break
                idx %= len(pooled)
                continue

            obj = items.pop()
            qtext = _normalized_q(obj)
            if qtext and qtext not in seen:
                seen.add(qtext)
                collected.append(obj)
                deficit -= 1

            idx = (idx + 1) % len(pooled)

    if len(collected) > total:
        random.shuffle(collected)
        collected = collected[:total]

    if len(collected) < total:
        print(f"[WARN] Could only gather {len(collected)} unique questions out of requested {total}.")

    _save_jsonl(collected, out_path)
    print(f"\n[OK] Generated {len(collected)} UNIQUE mixed questions → {out_path}")



def check_duplicate_questions(file_path: str):
    seen: Dict[str, Dict[str, str]] = {}
    duplicates: List[Dict[str, str]] = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            question_text = _normalized_q(q)
            if question_text in seen:
                original = seen[question_text]
                duplicates.append({
                    "duplicate_id": q.get("id"),
                    "duplicate_text": question_text,
                    "original_id": original["id"],
                    "original_text": original["question"]
                })
            else:
                seen[question_text] = {"id": q.get("id"), "question": question_text}

    if duplicates:
        print(f"Found {len(duplicates)} duplicate questions:\n")
        for d in duplicates:
            print(f"Original ID {d['original_id']}: {d['original_text']}")
            print(f"Duplicate ID {d['duplicate_id']}: {d['duplicate_text']}")
            print("-" * 80)
    else:
        print("No duplicate questions found")

def remove_duplicate_questions(input_file: str, output_file: str):
    seen = set()
    kept = 0
    removed = 0

    with open(input_file, "r", encoding="utf-8") as f_in, open(output_file, "w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            question_text = _normalized_q(q)

            if question_text not in seen:
                seen.add(question_text)
                f_out.write(json.dumps(q, ensure_ascii=False) + "\n")
                kept += 1
            else:
                removed += 1

    print(f"Finished! Kept {kept} unique questions, removed {removed} duplicates.")
    print(f"Clean file saved as: {output_file}")



def main():
    
    generate_examples(
        total=150,
        output_file="data/examples.jsonl",
        llm_mix=1.0,
    )

if __name__ == "__main__":
    main()
