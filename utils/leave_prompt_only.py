import json

def filter_jsonl(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f_in, \
         open(output_file, "w", encoding="utf-8") as f_out:
        count_in, count_out = 0, 0
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            count_in += 1
            try:
                obj = json.loads(line)
            except Exception as e:
                print(f"[warn] skipped bad line {count_in}: {e}")
                continue

            if "id" not in obj or "prompt" not in obj:
                continue

            new_obj = {"id": obj["id"], "prompt": obj["prompt"]}
            f_out.write(json.dumps(new_obj, ensure_ascii=False) + "\n")
            count_out += 1

    print(f"[done] read {count_in} lines, wrote {count_out} lines to {output_file}")


filter_jsonl("500_shuffeled_questions.jsonl", "500_prompts_questions.jsonl")
