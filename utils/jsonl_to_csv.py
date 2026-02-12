#!/usr/bin/env python3
import json, csv, argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

def flatten(obj: Any, parent_key: str = "", sep: str = ".") -> Dict[str, Any]:
    """Flatten nested dicts; encode complex lists as JSON strings; join scalar lists with '; '."""
    items: List[tuple] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            items.extend(flatten(v, new_key, sep=sep).items())
    elif isinstance(obj, list):
        if all(not isinstance(x, (dict, list)) for x in obj):
            items.append((parent_key, "; ".join("" if x is None else str(x) for x in obj)))
        else:
            items.append((parent_key, json.dumps(obj, ensure_ascii=False)))
    else:
        items.append((parent_key, obj))
    return dict(items)

def iter_jsonl(path: Path, encoding: str = "utf-8") -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding=encoding) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    yield rec
                else:
                    yield {"value": rec}  # wrap non-dict
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping line {i}: {e}")

def write_row(writer: csv.DictWriter, flat: Dict[str, Any], fieldnames: List[str], na: str):
    row = {}
    for k in fieldnames:
        val = flat.get(k, na)
        if val is None:
            val = na
        row[k] = val
    writer.writerow(row)

def main():
    p = argparse.ArgumentParser(description="Convert JSONL to CSV (flattens nested objects).")
    p.add_argument("jsonl", help="Input .jsonl file")
    p.add_argument("csv", help="Output .csv file")
    p.add_argument("--sep", default=".", help="Separator for flattened keys (default: '.')")
    p.add_argument("--encoding", default="utf-8", help="File encoding (default: utf-8)")
    p.add_argument("--na", default="", help="Value for missing/None fields (default: empty)")
    p.add_argument("--columns", default="", help="Comma-separated columns to keep (optional)")
    args = p.parse_args()

    in_path = Path(args.jsonl)
    out_path = Path(args.csv)
    if not in_path.exists():
        raise FileNotFoundError(in_path)

    # If columns explicit → stream once
    if args.columns.strip():
        fieldnames = [c.strip() for c in args.columns.split(",") if c.strip()]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fieldnames)
            writer.writeheader()
            for rec in iter_jsonl(in_path, encoding=args.encoding):
                flat = flatten(rec, sep=args.sep)
                write_row(writer, flat, fieldnames, args.na)
        print(f"✓ Wrote CSV with specified columns to {out_path}")
        return

    # Otherwise: two passes (discover header, then write)
    header: Set[str] = set()
    # Pass 1: gather all keys
    for rec in iter_jsonl(in_path, encoding=args.encoding):
        header.update(flatten(rec, sep=args.sep).keys())
    fieldnames = sorted(header)

    # Pass 2: write rows
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()
        for rec in iter_jsonl(in_path, encoding=args.encoding):
            flat = flatten(rec, sep=args.sep)
            write_row(writer, flat, fieldnames, args.na)

    print(f"✓ Wrote CSV with {len(fieldnames)} columns to {out_path}")

if __name__ == "__main__":
    main()



# python jsonl_to_csv.py sampled_80_questions.jsonl sampled_80.csv
