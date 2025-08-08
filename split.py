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

def compute_stats(rows):
    """Return:
       - per_masechet: {masechet: {"total": n, "difficulty": {1:n1,2:n2,3:n3}}}
       - overall_difficulty: {1:n1,2:n2,3:n3}
    """
    per_masechet = {}
    overall = Counter()
    for r in rows:
        meta = r.get("metadata", {})
        masechet = meta.get("masechet") or "Unknown"
        diff = meta.get("difficulty")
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
# Sampling 46 per masechet (or all if <46), balancing difficulty
# ---------------------------------------------------

def sample_ids_per_masechet(questions_jsonl, seed=42, per_masechet_cap=46):
    """
    Returns a set of selected IDs (<= per_masechet_cap per masechet if possible),
    with an even split across difficulties where available.
    """
    rng = random.Random(seed)
    data = load_jsonl(questions_jsonl)

    # Group question IDs by (masechet, difficulty)
    by_m = defaultdict(lambda: defaultdict(list))  # masechet -> difficulty -> [ids]
    for q in data:
        mid = q.get("id")
        meta = q.get("metadata", {})
        m = meta.get("masechet") or "Unknown"
        d = meta.get("difficulty")
        by_m[m][d].append(mid)

    # Shuffle inside each difficulty bucket for randomness
    for m, dmap in by_m.items():
        for d in dmap:
            rng.shuffle(dmap[d])

    selected_ids = set()

    for m, dmap in by_m.items():
        # Target per difficulty: split per_masechet_cap as evenly as possible among {1,2,3}
        targets = {1: per_masechet_cap // 3, 2: per_masechet_cap // 3, 3: per_masechet_cap // 3}
        remainder = per_masechet_cap - sum(targets.values())
        for d in (1,2,3):
            if remainder <= 0:
                break
            targets[d] += 1
            remainder -= 1

        # First pass: take up to target from each difficulty
        picked = []
        for d in (1,2,3):
            pool = dmap.get(d, [])
            take = min(len(pool), targets[d])
            picked.extend(pool[:take])

        # If we still don't have per_masechet_cap, fill from leftovers (any difficulty)
        if len(picked) < per_masechet_cap:
            leftovers = []
            for d in (1,2,3):
                pool = dmap.get(d, [])
                leftovers.extend(pool[targets[d]:])  # remaining after the target slice
            rng.shuffle(leftovers)
            need = per_masechet_cap - len(picked)
            picked.extend(leftovers[:need])

        # If this masechet has fewer than cap in total, we just take all we can
        # (picked is already <= total available).
        selected_ids.update(picked)

    return selected_ids

# ---------------------------------------------------
# Build the shuffled sample prompts + chunk into 50-file batches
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

    # 1) Decide which question IDs to keep (46 per masechet or all if fewer)
    selected_ids = sample_ids_per_masechet(
        questions_jsonl=source_questions_jsonl,
        seed=seed,
        per_masechet_cap=per_masechet_cap
    )

    # 2) Load prompts and filter to selected IDs
    prompts = load_jsonl(source_prompts_jsonl)
    sample = [p for p in prompts if p.get("id") in selected_ids]

    # 3) Shuffle to avoid same-masechet blocks
    rng.shuffle(sample)

    # 4) Write the single shuffled sample file
    write_jsonl(sample_output_jsonl, sample)

    # 5) Stats for the sample
    per_m, overall = compute_stats(sample)
    stats_text = format_stats_text(per_m, overall)
    with open(stats_output_txt, "w", encoding="utf-8") as f:
        f.write(stats_text)
    print(stats_text)
    print(f"\n✅ Wrote stats to {stats_output_txt}")

    # 6) Create folder and split into chunks of 50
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
    # Adjust paths if yours differ
    build_shuffled_sample_and_chunks(
        source_questions_jsonl="questions.jsonl",
        source_prompts_jsonl="questions_prompt.jsonl",
        sample_output_jsonl="questions_prompt_sample.jsonl",
        stats_output_txt="questions_prompt_sample_stats.txt",
        out_dir="model questions",
        chunk_size=50,
        seed=42,                  # set for reproducibility; change/remove for fresh shuffles
        per_masechet_cap=46       # use all if a masechet has <46
    )
