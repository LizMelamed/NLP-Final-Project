from collections import defaultdict
import json

def compute_statistics(jsonl_file='questions.jsonl', output_txt='stats.txt'):
    """
    Reads the generated JSONL and outputs:
    - Number of questions per masechet
    - Inside each masechet: number of questions by difficulty
    Saves the report to a text file as well.
    """
    stats = defaultdict(lambda: defaultdict(int))

    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            q = json.loads(line)
            masechet = q.get("metadata", {}).get("masechet") or "Unknown"
            difficulty = q.get("metadata", {}).get("difficulty")
            stats[masechet][difficulty] += 1

    report_lines = ["📊 Statistics:"]
    for masechet, diff_counts in stats.items():
        total = sum(diff_counts.values())
        report_lines.append(f"\n{masechet} — total {total} questions")
        for diff, count in sorted(diff_counts.items()):
            label = {1: "Easy", 2: "Medium", 3: "Hard"}.get(diff, diff)
            report_lines.append(f"  {label}: {count}")

    report_text = "\n".join(report_lines)

    # Print to console
    print(report_text)

    # Write to file
    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"\n✅ Statistics saved to {output_txt}")

    return stats
