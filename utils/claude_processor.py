import json
import time
import os
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI
import anthropic
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import random

# ============================================================================
# API KEY MANAGEMENT - SECRETS ONLY
# ============================================================================

def load_api_keys():
    """Load API keys from secrets.json file only"""
    secrets_file = Path('secrets.json')
    
    if not secrets_file.exists():
        print("ERROR: secrets.json file not found!")
        print("Please create secrets.json with your API keys:")
        print(json.dumps({
            "OPENAI_API_KEY": "your_openai_api_key_here",
            "ANTHROPIC_API_KEY": "your_anthropic_api_key_here"
        }, indent=2))
        return None
    
    try:
        with open(secrets_file, 'r') as f:
            api_keys = json.load(f)
        
        print("API keys loaded successfully from secrets.json")
        return api_keys
        
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON in secrets.json: {e}")
        return None

# ============================================================================
# PROMPT CREATION
# ============================================================================

def create_eval_prompt(original_prompt):
    """Create standardized prompt"""
    return f"""{original_prompt}

Instructions:
- If confident in answer, respond only with the correct letter (א, ב, ג, or ד)
- If not sure or don't know, write "לא יודע" instead of guessing
- Rate your confidence level from 1 to 10

Required format:
Answer: [א/ב/ג/ד] or "לא יודע"
Confidence: [1-10]"""

# ============================================================================
# PROCESSORS
# ============================================================================

class ChatGPTProcessor:
    def __init__(self, api_key, model="gpt-4o-mini", max_workers=5):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.max_workers = max_workers
        self.rate_limit_delay = 0.1

    def generate_response(self, prompt, max_tokens=200, temperature=0.1):
        try:
            enhanced_prompt = create_eval_prompt(prompt)
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert in Talmud and Jewish law."},
                    {"role": "user", "content": enhanced_prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95,
                tools=[]  # no browsing
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"API_ERROR: {str(e)}"

    def process_single_question(self, question_item):
        try:
            qid, prompt = question_item['id'], question_item['prompt']
            time.sleep(self.rate_limit_delay)
            start = time.time()
            raw = self.generate_response(prompt)
            return {
                "id": qid,
                "model": self.model,
                "response": raw,
                "generation_time": round(time.time() - start, 3),
                "timestamp": datetime.now().isoformat(),
                "error": raw.startswith("API_ERROR") if raw else True
            }
        except Exception as e:
            return {
                "id": question_item.get('id', 0),
                "model": self.model,
                "response": f"PROCESSING_ERROR: {str(e)}",
                "generation_time": 0,
                "timestamp": datetime.now().isoformat(),
                "error": True
            }

    def process_questions_parallel(self, questions, save_every=100):
        results = []
        chunk_size = self.max_workers * 20
        for chunk_start in range(0, len(questions), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(questions))
            chunk = questions[chunk_start:chunk_end]
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_q = {executor.submit(self.process_single_question, q): q for q in chunk}
                for future in tqdm(as_completed(future_to_q), total=len(chunk), desc=f"Chunk {chunk_start//chunk_size+1}"):
                    results.append(future.result())
            if len(results) % save_every == 0 or chunk_end == len(questions):
                self.save_intermediate_results(results, f"temp_{self.model}_responses_{len(results)}.jsonl")
        return results

    def save_intermediate_results(self, results, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            for r in results:
                json.dump(r, f, ensure_ascii=False)
                f.write('\n')


class ClaudeProcessor(ChatGPTProcessor):
    def __init__(self, api_key, model="claude-3-haiku-20240307", max_workers=5):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_workers = max_workers
        # Claude allows ~50 requests/min → 1.2s between requests
        self.rate_limit_delay = 1.3  

    def generate_response(self, prompt, max_tokens=200, temperature=0.1, max_retries=5):
        enhanced_prompt = create_eval_prompt(prompt)

        for attempt in range(max_retries):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    messages=[{"role": "user", "content": enhanced_prompt}]
                )
                return response.content[0].text.strip()

            except anthropic.RateLimitError:
                # Rate limit hit → backoff with jitter
                wait_time = self.rate_limit_delay * (attempt + 1) + random.uniform(0, 1)
                print(f"Rate limit hit. Waiting {wait_time:.1f}s before retry...")
                time.sleep(wait_time)
            except Exception as e:
                return f"API_ERROR: {str(e)}"

        return "API_ERROR: Max retries exceeded"

# ============================================================================
# UTILS
# ============================================================================

def load_questions(filename):
    if not Path(filename).exists():
        print(f"ERROR: File {filename} not found!")
        return []
    with open(filename, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def save_final_results(results, model_name):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{model_name}_responses_{ts}.jsonl"
    with open(fname, 'w', encoding='utf-8') as f:
        for r in results:
            json.dump(r, f, ensure_ascii=False)
            f.write('\n')
    print(f"Results saved: {fname}")
    return fname

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("API Response Collector")
    api_keys = load_api_keys()
    if not api_keys:
        return

    questions_file = input("Enter JSONL filename (default: questions.jsonl): ").strip() or "questions.jsonl"
    questions = load_questions(questions_file)
    if not questions:
        return

    print("\nChoose provider:")
    print("1. OpenAI (gpt-4o-mini / gpt-4o / gpt-3.5-turbo)")
    print("2. Anthropic (Claude 3 series)")
    provider_choice = input("Provider (1/2, default=1): ").strip()

    if provider_choice == "2":
        model = input("Claude model (default: claude-3-haiku-20240307): ").strip() or "claude-3-haiku-20240307"
        processor = ClaudeProcessor(api_keys['ANTHROPIC_API_KEY'], model=model)
    else:
        print("\nAvailable OpenAI models: gpt-4o-mini, gpt-4o, gpt-3.5-turbo")
        model = input("OpenAI model (default=gpt-4o-mini): ").strip() or "gpt-4o-mini"
        processor = ChatGPTProcessor(api_keys['OPENAI_API_KEY'], model=model)

    print("\nTesting first question...")
    test = processor.process_single_question(questions[0])
    print(json.dumps(test, ensure_ascii=False, indent=2))
    if test['error']:
        print("Test failed! Check keys/billing.")
        return
    print("Test successful!")

    confirm = input(f"Run all {len(questions)} questions? (y/N): ").strip().lower()
    if confirm != "y":
        return

    results = processor.process_questions_parallel(questions)
    save_final_results(results, model)

if __name__ == "__main__":
    main()
