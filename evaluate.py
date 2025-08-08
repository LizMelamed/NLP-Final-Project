import json
import os

def evaluate_from_files(jsonl_path, answers_json_path):
    # Load ground truth from JSONL
    ground_truth = {}
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            # Use the field that actually holds the correct answer
            ground_truth[item['id']] = item['correct_letter']
    
    # Load predictions from JSON
    with open(answers_json_path, 'r', encoding='utf-8') as f:
        predictions = json.load(f)

    # Only evaluate IDs that exist in both predictions and ground truth
    eval_ids = [pred['id'] for pred in predictions if pred['id'] in ground_truth]

    total = len(eval_ids)
    correct = sum(1 for pred in predictions 
                  if pred['id'] in ground_truth and ground_truth[pred['id']] == pred['answer'])

    if total == 0:
        print("No matching IDs between predictions and ground truth.")
        return 0, 0

    print(f"Correct: {correct} / {total} ({correct/total:.2%} accuracy)")
    return correct, total

# Example usage
evaluate_from_files(
    'questions.jsonl',
    os.path.join('models reponses', 'antropic_ClaudeSonnet4.json')
)
