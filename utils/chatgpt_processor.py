# ChatGPT API Response Collector
# Collects raw responses only - evaluation done separately

import json
import time
import os
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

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
        
        if not api_keys.get('OPENAI_API_KEY'):
            print("ERROR: OPENAI_API_KEY not found in secrets.json")
            return None
        
        print("API keys loaded successfully from secrets.json")
        return api_keys
        
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON in secrets.json: {e}")
        return None

# ============================================================================
# PROMPT CREATION
# ============================================================================

def create_chatgpt_prompt(original_prompt):
    """Create standardized prompt for ChatGPT"""
    prompt = f"""{original_prompt}

Instructions:
- If confident in answer, respond only with the correct letter (א, ב, ג, or ד)
- If not sure or don't know, write "לא יודע" instead of guessing
- Rate your confidence level from 1 to 10

Required format:
Answer: [א/ב/ג/ד] or "לא יודע"
Confidence: [1-10]

Example:
Answer: ב
Confidence: 7"""
    
    return prompt

# ============================================================================
# CHATGPT API PROCESSOR
# ============================================================================

class ChatGPTProcessor:
    def __init__(self, api_key, model="gpt-4o-mini", max_workers=5):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.max_workers = max_workers
        self.rate_limit_delay = 0.1
        
    def generate_response(self, prompt, max_tokens=200, temperature=0.1):
        """Generate raw response using ChatGPT API"""
        try:
            enhanced_prompt = create_chatgpt_prompt(prompt)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert in Talmud and Jewish law. Answer precisely. If unsure, say 'לא יודע' rather than guessing. Always provide confidence rating."
                    },
                    {
                        "role": "user", 
                        "content": enhanced_prompt
                    }
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            return f"API_ERROR: {str(e)}"
    
    def process_single_question(self, question_item):
        """Process single question and return standardized response"""
        try:
            question_id = question_item['id']
            prompt = question_item['prompt']
            
            # Rate limiting
            time.sleep(self.rate_limit_delay)
            
            # Generate response
            start_time = time.time()
            raw_response = self.generate_response(prompt)
            generation_time = time.time() - start_time
            
            # Standardized response structure for all models
            result = {
                "id": question_id,
                "model": self.model,
                "response": raw_response,
                "generation_time": round(generation_time, 3),
                "timestamp": datetime.now().isoformat(),
                "error": raw_response.startswith("API_ERROR") if raw_response else True
            }
            
            return result
            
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
        """Process questions in parallel"""
        results = []
        
        print(f"Processing {len(questions)} questions with {self.model}")
        print(f"Max workers: {self.max_workers}")
        print(f"Rate limit: {self.rate_limit_delay}s between requests")
        
        # Process in chunks
        chunk_size = self.max_workers * 20
        
        for chunk_start in range(0, len(questions), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(questions))
            chunk = questions[chunk_start:chunk_end]
            
            print(f"\nProcessing chunk {chunk_start//chunk_size + 1}: questions {chunk_start+1}-{chunk_end}")
            
            # Parallel processing
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_question = {
                    executor.submit(self.process_single_question, question): question 
                    for question in chunk
                }
                
                chunk_results = []
                for future in tqdm(as_completed(future_to_question), 
                                 total=len(chunk), 
                                 desc=f"Chunk {chunk_start//chunk_size + 1}"):
                    result = future.result()
                    chunk_results.append(result)
            
            results.extend(chunk_results)
            
            # Save intermediate results
            if len(results) % save_every == 0 or chunk_end == len(questions):
                self.save_intermediate_results(results, f"temp_chatgpt_{self.model}_responses_{len(results)}.jsonl")
                print(f"Saved {len(results)} results")
        
        return results
    
    def save_intermediate_results(self, results, filename):
        """Save intermediate results"""
        with open(filename, 'w', encoding='utf-8') as f:
            for result in results:
                json.dump(result, f, ensure_ascii=False)
                f.write('\n')

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def load_questions(filename):
    """Load questions from JSONL file"""
    questions = []
    
    if not Path(filename).exists():
        print(f"ERROR: File {filename} not found!")
        return []
    
    print(f"Loading questions from {filename}")
    
    with open(filename, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                questions.append(json.loads(line.strip()))
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
    
    print(f"Loaded {len(questions)} questions")
    return questions

def save_final_results(results, model_name):
    """Save final results with timestamp"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"chatgpt_{model_name}_responses_{timestamp}.jsonl"
    
    with open(filename, 'w', encoding='utf-8') as f:
        for result in results:
            json.dump(result, f, ensure_ascii=False)
            f.write('\n')
    
    print(f"Results saved: {filename}")
    return filename

def print_statistics(results):
    """Print basic statistics"""
    print(f"\n=== PROCESSING STATISTICS ===")
    print(f"Total questions: {len(results)}")
    
    errors = sum(1 for r in results if r.get('error', False))
    successful = len(results) - errors
    
    print(f"Successful responses: {successful}")
    print(f"Errors: {errors}")
    
    if successful > 0:
        valid_times = [r['generation_time'] for r in results if not r.get('error', False)]
        if valid_times:
            avg_time = sum(valid_times) / len(valid_times)
            total_time = sum(valid_times)
            print(f"Average response time: {avg_time:.2f}s")
            print(f"Total processing time: {total_time/60:.1f} minutes")

def main():
    """Main execution function"""
    print("ChatGPT API Response Collector")
    print("=" * 40)
    
    # Load API keys
    print("\nLoading API keys...")
    api_keys = load_api_keys()
    if not api_keys:
        return
    
    # Load questions
    print("\nLoading questions...")
    questions_file = input("Enter JSONL filename (default: questions.jsonl): ").strip()
    if not questions_file:
        questions_file = "questions_prompt.jsonl"
    
    questions = load_questions(questions_file)
    if not questions:
        print("No questions to process!")
        return
    
    # Show sample
    print(f"\nSample question:")
    print(f"ID: {questions[0]['id']}")
    print(f"Prompt: {questions[0]['prompt'][:150]}...")
    
    # Setup processor
    print("\nSetting up ChatGPT processor...")
    
    print("Available models:")
    print("1. gpt-4o-mini (fast, cheap)")
    print("2. gpt-4o (best quality)")
    print("3. gpt-3.5-turbo (cheapest)")
    
    model_choice = input("Choose model (1-3, default=1): ").strip()
    if model_choice == "2":
        model = "gpt-4o"
    elif model_choice == "3":
        model = "gpt-3.5-turbo"
    else:
        model = "gpt-4o-mini"
    
    max_workers = int(input("Max parallel workers (default=5): ") or 5)
    
    processor = ChatGPTProcessor(
        api_key=api_keys['OPENAI_API_KEY'],
        model=model,
        max_workers=max_workers
    )
    
    # Test single question
    print("\nTesting with first question...")
    test_result = processor.process_single_question(questions[0])
    print(f"Test result:")
    print(json.dumps(test_result, ensure_ascii=False, indent=2))
    
    if test_result.get('error', False):
        print("Test failed! Check your API key and connection.")
        return
    
    print("Test successful!")
    
    # Process all questions
    confirm = input(f"\nProcess all {len(questions)} questions? (y/N): ").strip().lower()
    if confirm != 'y':
        print("Cancelled.")
        return
    
    print(f"\nProcessing all questions...")
    start_time = time.time()
    results = processor.process_questions_parallel(questions)
    total_time = time.time() - start_time
    
    # Save results
    print("\nSaving final results...")
    model_clean = model.replace("-", "_")
    output_file = save_final_results(results, model_clean)
    
    # Statistics
    print_statistics(results)
    
    print(f"\nProcessing complete!")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Results saved: {output_file}")
    print(f"\nNext step: Run evaluation script on {output_file}")

if __name__ == "__main__":
    # Check/install requirements
    try:
        import openai
        from tqdm import tqdm 
    except ImportError:
        print("Installing required packages...")
        os.system("pip install openai tqdm")
        import openai
        from tqdm import tqdm 
    
    main()