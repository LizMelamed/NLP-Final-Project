import os
import json
import random
from collections import defaultdict, Counter
from math import ceil

# ---------------------------------------------------
# Helpers
# ---------------------------------------------------

def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def compute_stats(rows, questions_lookup):
    """Compute stats using metadata from the full questions file."""
    per_masechet = {}
    overall = Counter()
    for r in rows:
        q_meta = questions_lookup.get(r.get("id"), {}).get("metadata", {})
        masechet = q_meta.get("masechet") or "Unknown"
        diff = q_meta.get("difficulty")
        per_masechet.setdefault(masechet, {"total": 0, "difficulty": Counter()})
        per_masechet[masechet]["total"] += 1
        if diff is not None:
            per_masechet[masechet]["difficulty"][diff] += 1
            overall[diff] += 1
    return per_masechet, dict(overall)

def format_stats_text(per_masechet, overall):
    lines = ["📊 Sample statistics"]
    # Per masechet
    for m in sorted(per_masechet.keys()):
        total = per_masechet[m]["total"]
        dc = per_masechet[m]["difficulty"]
        lines.append(f"\n{m} — total {total}")
        for d in (1, 2, 3):
            lines.append(f"  {['Easy','Medium','Hard'][d-1]}: {dc.get(d,0)}")
    # Overall
    lines.append("\nOverall difficulty:")
    for d in (1, 2, 3):
        lines.append(f"  {['Easy','Medium','Hard'][d-1]}: {overall.get(d,0)}")
    return "\n".join(lines)

# ---------------------------------------------------
# Sampling
# ---------------------------------------------------

def sample_ids_per_masechet(questions, seed=42, per_masechet_cap=46):
    rng = random.Random(seed)

    # Group question IDs by (masechet, difficulty)
    by_m = defaultdict(lambda: defaultdict(list))
    for q in questions:
        mid = q.get("id")
        meta = q.get("metadata", {})
        m = meta.get("masechet") or "Unknown"
        d = meta.get("difficulty")
        by_m[m][d].append(mid)

    # Shuffle inside each difficulty bucket
    for m, dmap in by_m.items():
        for d in dmap:
            rng.shuffle(dmap[d])

    selected_ids = set()

    for m, dmap in by_m.items():
        targets = {1: per_masechet_cap // 3, 2: per_masechet_cap // 3, 3: per_masechet_cap // 3}
        remainder = per_masechet_cap - sum(targets.values())
        for d in (1, 2, 3):
            if remainder <= 0:
                break
            targets[d] += 1
            remainder -= 1

        picked = []
        for d in (1, 2, 3):
            pool = dmap.get(d, [])
            take = min(len(pool), targets[d])
            picked.extend(pool[:take])

        if len(picked) < per_masechet_cap:
            leftovers = []
            for d in (1, 2, 3):
                leftovers.extend(dmap.get(d, [])[targets[d]:])
            rng.shuffle(leftovers)
            need = per_masechet_cap - len(picked)
            picked.extend(leftovers[:need])

        selected_ids.update(picked)

    return selected_ids

# ---------------------------------------------------
# Main builder
# ---------------------------------------------------

def build_shuffled_sample_and_chunks(
    source_questions_jsonl="questions.jsonl",
    source_prompts_jsonl="questions_prompt.jsonl",
    sample_output_jsonl="questions_prompt_sample.jsonl",
    stats_output_txt="questions_prompt_sample_stats.txt",
    out_dir="model questions",
    chunk_size=50,
    seed=42,
    per_masechet_cap=46
):
    rng = random.Random(seed)

    # Load full questions and prompts
    questions = load_jsonl(source_questions_jsonl)
    prompts = load_jsonl(source_prompts_jsonl)

    # Make lookup for metadata
    questions_lookup = {q["id"]: q for q in questions}

    # Decide which IDs to keep
    selected_ids = sample_ids_per_masechet(
        questions=questions,
        seed=seed,
        per_masechet_cap=per_masechet_cap
    )

    # Filter prompts
    sample = [p for p in prompts if p.get("id") in selected_ids]

    # Shuffle
    rng.shuffle(sample)

    # Save sample
    write_jsonl(sample_output_jsonl, sample)

    # Stats
    per_m, overall = compute_stats(sample, questions_lookup)
    stats_text = format_stats_text(per_m, overall)
    with open(stats_output_txt, "w", encoding="utf-8") as f:
        f.write(stats_text)
    print(stats_text)
    print(f"\n✅ Wrote stats to {stats_output_txt}")

    # Chunk into files
    os.makedirs(out_dir, exist_ok=True)
    n = len(sample)
    n_files = ceil(n / chunk_size) if n else 0
    for i in range(n_files):
        chunk = sample[i*chunk_size:(i+1)*chunk_size]
        path = os.path.join(out_dir, f"prompt_{i+1}.jsonl")
        write_jsonl(path, chunk)
    print(f"✅ Wrote {n_files} files to '{out_dir}' (chunk size {chunk_size}). Total questions: {n}")

# ---------------------------------------------------
# Run
# ---------------------------------------------------

if __name__ == "__main__":
    build_shuffled_sample_and_chunks()
