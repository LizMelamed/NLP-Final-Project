import json

def extract_id_and_prompt(input_jsonl, output_jsonl):
    with open(input_jsonl, 'r', encoding='utf-8') as infile, \
         open(output_jsonl, 'w', encoding='utf-8') as outfile:
        
        for line in infile:
            if not line.strip():
                continue
            obj = json.loads(line)
            new_obj = {
                "id": obj["id"],
                "prompt": obj["prompt"]
            }
            outfile.write(json.dumps(new_obj, ensure_ascii=False) + "\n")

    print(f"✅ Saved {output_jsonl}")

# Example usage
extract_id_and_prompt(
    "questions.jsonl",
    "questions_prompt.jsonl"
)
