#!/usr/bin/env python3
"""
Run end-to-end:
- Read prompts from examples.jsonl (id + prompt)
- Call collect_model_responses.py to get responses into ./res
- Evaluate each model using evaluation.py
- Write summaries + detailed results into ./evaluations
"""

import os
import json
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional

# --- your evaluator helpers (unchanged logic) ---
from evaluation import parse_model_response, evaluate_responses

# ------------------------------------------------------------------------------
# Config (hard-coded defaults you asked for)
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_GT      = BASE_DIR / "data" / "examples.jsonl"      # ground-truth (id + correct_letter inside)
COLLECT_SCRIPT  = BASE_DIR / "collect_model_responses.py"    # the model-caller
RES_DIR         = BASE_DIR / "res"
EVAL_DIR        = BASE_DIR / "evaluations"

# File name prefixes created by the collector (must match provider .name)
MODEL_PREFIXES = {
    "openai":    "openai_gpt-4o-mini",
    "gemini":    "gemini_1.5_flash",
    "anthropic": "claude-3-haiku",
}

# ------------------------------------------------------------------------------
# IO helpers
# ------------------------------------------------------------------------------
def ensure_dirs():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)


def load_ground_truth(ground_truth_path: str) -> Dict[str, str]:
    """Load ground-truth answers (letters) from JSONL. Keys are STRING IDs."""
    ground_truth: Dict[str, str] = {}
    print(f"Loading ground truth from: {ground_truth_path}")

    with open(ground_truth_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                raw_id = item.get('id')
                if raw_id is None:
                    print(f"Warning: Missing id (line {line_num})")
                    continue
                qid = str(raw_id)  # <-- force string ID

                correct_answer = None
                for field in ['correct_letter', 'correct_answer', 'answer', 'ground_truth']:
                    if field in item and item[field]:
                        correct_answer = item[field]
                        break
                if correct_answer is None:
                    print(f"Warning: No correct answer for ID {qid} (line {line_num})")
                    continue
                ground_truth[qid] = str(correct_answer).strip()
            except Exception as e:
                print(f"Error parsing ground truth line {line_num}: {e}")

    print(f"Loaded {len(ground_truth)} ground truth answers")
    return ground_truth



def load_model_responses(responses_path: str) -> Dict[str, Dict[str, Any]]:
    """Load model responses from JSONL and parse each response text. Keys are STRING IDs."""
    responses: Dict[str, Dict[str, Any]] = {}
    print(f"Loading model responses from: {responses_path}")

    with open(responses_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                raw_id = item.get('id')
                if raw_id is None:
                    print(f"Warning: Missing id in responses (line {line_num})")
                    continue
                qid = str(raw_id)  # <-- force string ID

                raw = item.get('response', '') or ''
                grade, answer, confidence = parse_model_response(raw)

                responses[qid] = {
                    'raw_response': raw,
                    'grade': grade,
                    'answer': answer,
                    'confidence': confidence,
                    'model': item.get('model', 'unknown'),
                    'generation_time': item.get('generation_time', 0),
                    'error': item.get('error', False),
                }
            except Exception as e:
                print(f"Error parsing response line {line_num}: {e}")

    print(f"Loaded {len(responses)} model responses")
    return responses


def save_detailed_results(results: Dict[str, Any], out_json: Path, model_name: str) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": model_name,
        "evaluation_date": datetime.now().isoformat(),
        "total_questions": results["total_questions"],
        "metrics": {
            "correct": results["correct"],
            "incorrect": results["incorrect"],
            "not_attempted": results["not_attempted"],
            "errors": results["errors"],
            "overall_correct": results["overall_correct"],
            "correct_given_attempted": results["correct_given_attempted"],
            "f_score": results["f_score"],
            "attempt_rate": results["attempt_rate"],
            "avg_confidence": results["avg_confidence"],
            "avg_generation_time": results["avg_generation_time"],
        },
    }
    summary_path = out_json.with_name(out_json.stem + "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "detailed_results": results["details"]}, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved evaluation → {summary_path.name}, {out_json.name}")

# ------------------------------------------------------------------------------
# Discovery & collection
# ------------------------------------------------------------------------------
def newest_file_with_prefix(directory: Path, prefix: str) -> Optional[Path]:
    files = list(directory.glob(f"{prefix}_*.jsonl"))
    if not files:
        return None
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0]

def run_collection(input_jsonl: Path, models: List[str], secrets_path: Path = Path("secrets.json")) -> None:
    """
    Hard-coded call to the collector script (as requested).
    Equivalent CLI:
      python collect_model_responses.py --in <input_jsonl> --res-dir res --models <models...>
    """
    if not COLLECT_SCRIPT.exists():
        raise FileNotFoundError(f"Collector script not found: {COLLECT_SCRIPT}")

    cmd = [
        "python",
        str(COLLECT_SCRIPT),
        "--in", str(input_jsonl),
        "--res-dir", str(RES_DIR),
        "--secrets", str(secrets_path),
        "--models", *models,
    ]
    print(f"[RUN] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(BASE_DIR))
    if proc.returncode != 0:
        raise RuntimeError("collect_model_responses.py failed")

# ------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------
def evaluate_model(ground_truth: Path, response_file: Path, out_dir: Path):
    gt = load_ground_truth(ground_truth)
    mr = load_model_responses(response_file)
    if not gt or not mr:
        print(f"[WARN] Skipping {response_file.name}: missing GT or responses.")
        return
    results = evaluate_responses(gt, mr)
    model_name = response_file.stem  # includes prefix+timestamp; fine for filenames
    save_detailed_results(results, out_dir / f"{model_name}_evaluation.json", model_name)

# ------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="End-to-end run: collect responses then evaluate")
    parser.add_argument("--gt", default=str(DEFAULT_GT), help="Ground-truth JSONL (default: data/examples.jsonl)")
    parser.add_argument("--models", nargs="+", default=["openai", "gemini", "anthropic"],
                        choices=["openai", "gemini", "anthropic"], help="Which providers to call")
    parser.add_argument("--secrets", default="secrets.json", help="Path to secrets.json")
    parser.add_argument("--skip-collect", action="store_true", help="Skip calling the collector (use existing files in ./res)")
    args = parser.parse_args()

    ensure_dirs()

    ground_truth = Path(args.gt).resolve()
    if not ground_truth.exists():
        raise FileNotFoundError(f"Ground truth not found: {ground_truth}")

    # 1) Collect (unless skipped)
    if not args.skip_collect:
        run_collection(ground_truth, args.models, Path(args.secrets))

    # 2) Find newest response file per selected model
    found_files: List[Path] = []
    for key in args.models:
        prefix = MODEL_PREFIXES[key]
        rf = newest_file_with_prefix(RES_DIR, prefix)
        if rf is None:
            print(f"[WARN] No response file found in {RES_DIR} for prefix '{prefix}_*'")
        else:
            print(f"[FOUND] {key}: {rf.name}")
            found_files.append(rf)

    if not found_files:
        print("[ERR] No response files found to evaluate.")
        return

    # 3) Evaluate each
    for rf in found_files:
        print(f"\n[Eval] {rf.name}")
        evaluate_model(ground_truth, rf, EVAL_DIR)

    print("\n=== DONE ===")
    print(f"- Responses dir:   {RES_DIR}")
    print(f"- Evaluations dir: {EVAL_DIR}")

if __name__ == "__main__":
    main()
