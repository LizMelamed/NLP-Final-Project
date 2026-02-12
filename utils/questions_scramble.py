import json
import random

def shuffle_correct_answers(input_file, output_file):
    # Read JSONL file (one JSON object per line)
    questions = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():  # Skip empty lines
                questions.append(json.loads(line))

    # Hebrew letters for options
    letters = ["א", "ב", "ג", "ד"]

    for item in questions:
        options = item["options"]
        correct_idx = item["correct_index"]

        # Extract correct answer
        correct_answer = options[correct_idx]

        # Shuffle options
        shuffled = options[:]
        random.shuffle(shuffled)

        # Find new correct index
        new_correct_idx = shuffled.index(correct_answer)

        # Update fields
        item["options"] = shuffled
        item["options_map"] = {letters[i]: shuffled[i] for i in range(len(shuffled))}
        item["correct_index"] = new_correct_idx
        item["correct_letter"] = letters[new_correct_idx]
        item["correct_answer"] = correct_answer

        # Rebuild prompt
        options_text = " ".join([f"{letters[i]}. {shuffled[i]}" for i in range(len(shuffled))])
        item["prompt"] = f"שאלה: {item['question']} אפשרויות: {options_text} בחר באות שמתאימה לתשובה הנכונה בלבד (למשל: א, ב, ג או ד)."

    # Save as JSONL file (one JSON object per line)
    with open(output_file, "w", encoding="utf-8") as f:
        for item in questions:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"Shuffled and saved {len(questions)} questions to {output_file}")

# Example usage
shuffle_correct_answers("advanced_questions_dataset.jsonl", "500_shuffeled_questions.jsonl")
