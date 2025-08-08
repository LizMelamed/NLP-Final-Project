import json, re, html

HEBREW_LETTERS = ['א', 'ב', 'ג', 'ד']
LETTER_TO_INDEX = {l: i for i, l in enumerate(HEBREW_LETTERS)}

# --- reuse the same normalizer so comparisons are consistent ---
def normalize_hebrew(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"&quot(?!;)", "&quot;", text)
    text = re.sub(r"&#34(?!;)", "&#34;", text)
    text = re.sub(r"&apos(?!;)", "&apos;", text)
    text = re.sub(r"&#39(?!;)", "&#39;", text)
    text = re.sub(r"&amp(?!;)", "&amp;", text)
    text = re.sub(r"&nbsp(?!;)", "&nbsp;", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ").replace("\u200f", "")
    text = re.sub(r"^[\?\uFFFD]+\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace('"', '״').replace("'", "׳")
    return text

def _norm_for_match(s: str) -> str:
    # lighter normalization for exact matching inside options
    s = normalize_hebrew(s or "")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def reconcile_with_gold(
    shuffled_path: str = "questions.jsonl",
    gold_path: str = "questions_gold.jsonl",
    out_path: str = "questions_reconciled.jsonl",
    report_path: str = "reconcile_report.txt",
) -> dict:
    """
    Ensure each row in shuffled dataset matches the site's gold answer.
    - If gold correct_answer is found in options: fix index/letter/answer.
    - If not found: leave as-is and report.
    Returns a summary dict and writes a small report file.
    """
    shuffled = read_jsonl(shuffled_path)
    gold = read_jsonl(gold_path)

    # map gold by id
    gold_by_id = {row["id"]: row for row in gold}

    fixed = 0
    missing_in_gold = 0
    not_found_in_options = 0
    total_checked = 0

    report_lines = []

    for row in shuffled:
        qid = row.get("id")
        if qid not in gold_by_id:
            missing_in_gold += 1
            continue

        total_checked += 1
        gold_answer = _norm_for_match(gold_by_id[qid].get("correct_answer", ""))

        options = row.get("options", [])
        options_map = row.get("options_map", {})
        # Normalize options for matching
        norm_options = [_norm_for_match(o) for o in options]

        if gold_answer in norm_options:
            new_index = norm_options.index(gold_answer)
            new_letter = HEBREW_LETTERS[new_index]
            # Update row fields
            row["correct_index"] = new_index
            row["correct_letter"] = new_letter
            row["correct_answer"] = options[new_index]
            # Rebuild options_map in order א/ב/ג/ד
            row["options_map"] = {l: opt for l, opt in zip(HEBREW_LETTERS, options)}
            fixed += 1
        else:
            not_found_in_options += 1
            report_lines.append(f"[WARN] id={qid}: gold answer not in options.\n"
                                f"  gold='{gold_answer}'\n"
                                f"  options={norm_options}\n")

    write_jsonl(shuffled, out_path)

    summary = {
        "total_shuffled_rows": len(shuffled),
        "total_gold_rows": len(gold),
        "total_checked": total_checked,
        "fixed": fixed,
        "missing_in_gold": missing_in_gold,
        "not_found_in_options": not_found_in_options,
        "out_path": out_path,
    }

    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write("Reconciliation summary:\n")
        for k, v in summary.items():
            rf.write(f"{k}: {v}\n")
        rf.write("\nDetails:\n")
        rf.writelines(report_lines)

    print("Reconciliation summary:", summary)
    print(f"Report saved to {report_path}")
    return summary

# quick CLI example
if __name__ == "__main__":
    # after you've built questions.jsonl and questions_gold.jsonl:
    reconcile_with_gold(
        shuffled_path="questions.jsonl",
        gold_path="questions_gold.jsonl",
        out_path="questions_reconciled.jsonl",
        report_path="reconcile_report.txt",
    )
