# Gemini 1.5 Flash+Pro API Response Collector
# Collects raw responses only - evaluation done separately

import json
import time
import os
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import google.generativeai as genai
import logging # Added for better logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ============================================================================
# API KEY MANAGEMENT
# ============================================================================

def load_api_keys():
    secrets_file = Path('secrets.json')
    if not secrets_file.exists():
        logging.error("ERROR: secrets.json file not found! Please create it with your GEMINI_API_KEY.")
        return None
    try:
        with open(secrets_file, 'r') as f:
            api_keys = json.load(f)
        if not api_keys.get('GEMINI_API_KEY'):
            logging.error("ERROR: GEMINI_API_KEY not found in secrets.json. Please ensure it's present.")
            return None
        logging.info("API key loaded successfully.")
        return api_keys
    except json.JSONDecodeError:
        logging.error(f"ERROR: Could not decode secrets.json. Is it valid JSON?")
        return None
    except Exception as e:
        logging.error(f"ERROR loading API keys: {e}")
        return None

# ============================================================================
# PROMPT CREATION
# ============================================================================

def create_gemini_prompt(original_prompt):
    """
    Enhances the original prompt with specific instructions for Gemini's response format.
    """
    return f"""{original_prompt}

ענה על השאלה. כתוב את התשובה בפורמט הבא:
תשובה: [א/ב/ג/ד] או "לא יודע"
ביטחון: מספר מ-1 עד 10
"""

# ============================================================================
# GEMINI PROCESSOR
# ============================================================================

class GeminiProcessor:
    def __init__(self, api_key, max_workers=5):
        genai.configure(api_key=api_key)
        # Corrected model names to publicly available versions
        self.flash = genai.GenerativeModel("gemini-1.5-flash")
        self.pro = genai.GenerativeModel("gemini-1.5-pro")
        self.max_workers = max_workers
        self.rate_limit_delay = 0.2  # throttle a bit

        logging.info(f"Initialized GeminiProcessor with models: {self.flash.model_name} and {self.pro.model_name}")

    def _call_model(self, model, prompt, max_tokens=1024, temperature=0.3, top_p=0.95):
        """
        Internal function to call a specific Gemini model and handle its response.
        Includes more specific error logging.
        """
        model_name = model.model_name # Get model name for logging
        try:
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                ),
                tools=[],  # 🚫 disable search
                safety_settings=[
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
                ]
            )

            if response.candidates:
                cand = response.candidates[0]
                # logging.debug(f"DEBUG candidate from {model_name}: {cand}") # Use debug for verbose candidate info
                
                if hasattr(cand, "content") and cand.content.parts:
                    text = "".join(
                        part.text for part in cand.content.parts if hasattr(part, "text")
                    ).strip()
                    if text:
                        return text
                    else:
                        logging.warning(f"Model {model_name} returned candidate with empty text content. Finish reason: {cand.finish_reason}")
                        return "API_ERROR: Model returned empty text content"
                else:
                    logging.warning(f"Model {model_name} returned candidate without content parts or malformed. Finish reason: {cand.finish_reason}")
                    return "API_ERROR: Model returned malformed candidate response"
            else:
                logging.warning(f"Model {model_name} returned no candidates for prompt (first 50 chars): {prompt[:50]}...")
                # Check for prompt feedback if no candidates were returned
                if response.prompt_feedback and response.prompt_feedback.block_reason:
                    block_reason = response.prompt_feedback.block_reason.name
                    logging.warning(f"Prompt feedback block reason: {block_reason}")
                    return f"API_ERROR: Prompt blocked - {block_reason}"
                return "API_ERROR: No candidates returned"

        except genai.types.BlockedPromptException as e:
            logging.error(f"Model {model_name} - Prompt blocked: {e}")
            return f"API_ERROR: Prompt blocked - {str(e)}"
        except genai.types.StopCandidateException as e:
            logging.warning(f"Model {model_name} - Stop sequence encountered: {e}")
            return f"API_ERROR: Stop Candidate - {str(e)}"
        except genai.types.ClientOperationException as e:
            logging.error(f"Model {model_name} - Client error (network/auth/etc.): {e}")
            return f"API_ERROR: Client Operation - {str(e)}"
        except Exception as e:
            logging.error(f"Model {model_name} - Unexpected error during content generation: {e}")
            return f"API_ERROR: Unexpected error - {str(e)}"

    def generate_response(self, prompt):
        """Try Flash first, fallback to Pro if needed"""
        enhanced_prompt = create_gemini_prompt(prompt)

        # Try Flash
        text = self._call_model(self.flash, enhanced_prompt)
        if text and not text.startswith("API_ERROR"):
            return text
        
        logging.info(f"Flash model failed or returned API_ERROR, falling back to Pro for prompt: {prompt[:50]}...")

        # If Flash failed, try Pro
        text = self._call_model(self.pro, enhanced_prompt)
        if text and not text.startswith("API_ERROR"):
            return text

        return "API_ERROR: No valid response from Flash or Pro after fallback"

    def process_single_question(self, question_item):
        """Process one question with Flash→Pro fallback, return standardized JSON"""
        try:
            qid = question_item['id']
            prompt = question_item['prompt']

            time.sleep(self.rate_limit_delay)
            start_time = time.time()
            raw_response = self.generate_response(prompt)
            generation_time = time.time() - start_time

            # --- normalize Gemini Hebrew keys to English format ---
            if raw_response and not raw_response.startswith("API_ERROR"):
                # Replace Hebrew labels if they exist
                normalized = (
                    raw_response
                    .replace("תשובה:", "Answer:")
                    .replace("ביטחון:", "Confidence:")
                )
                error_flag = False
            else:
                normalized = raw_response
                error_flag = True

            return {
                "id": qid,
                "model": "gemini-2.5-flash→pro",
                "response": normalized,
                "generation_time": round(generation_time, 3),
                "timestamp": datetime.now().isoformat(),
                "error": error_flag
            }

        except Exception as e:
            return {
                "id": question_item.get('id', 0),
                "model": "gemini-2.5-flash→pro",
                "response": f"PROCESSING_ERROR: {str(e)}",
                "generation_time": 0,
                "timestamp": datetime.now().isoformat(),
                "error": True
            }


    def process_questions_parallel(self, questions, save_every=100):
        results = []
        chunk_size = self.max_workers * 20 # Process a manageable chunk at a time
        logging.info(f"Starting parallel processing for {len(questions)} questions with {self.max_workers} workers.")

        for chunk_start in range(0, len(questions), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(questions))
            chunk = questions[chunk_start:chunk_end]
            
            logging.info(f"Processing chunk {chunk_start//chunk_size + 1}/{len(questions)//chunk_size + 1} (questions {chunk_start+1}-{chunk_end}).")
            
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_question = {
                    executor.submit(self.process_single_question, q): q for q in chunk
                }
                chunk_results = []
                for future in tqdm(as_completed(future_to_question),
                                   total=len(chunk),
                                   desc=f"Processing Chunk {chunk_start//chunk_size + 1}"):
                    chunk_results.append(future.result())
            results.extend(chunk_results)
            
            # Save intermediate results
            if len(results) % save_every == 0 or chunk_end == len(questions):
                temp_filename = f"temp_gemini_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(results)}.jsonl"
                self.save_intermediate_results(results, temp_filename)
                logging.info(f"Intermediate results (total {len(results)}) saved to {temp_filename}")
        return results

    def save_intermediate_results(self, results, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            for r in results:
                json.dump(r, f, ensure_ascii=False)
                f.write('\n')

# ============================================================================
# UTILS
# ============================================================================

def load_questions(filename):
    """Loads questions from a JSONL file."""
    if not Path(filename).exists():
        logging.error(f"Error: Questions file '{filename}' not found.")
        return []
    questions = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                line = line.strip()
                if line:
                    questions.append(json.loads(line))
        logging.info(f"Loaded {len(questions)} questions from '{filename}'.")
        return questions
    except json.JSONDecodeError as e:
        logging.error(f"Error decoding JSON on line {i+1} of '{filename}': {e}")
        return []
    except Exception as e:
        logging.error(f"An unexpected error occurred while loading questions from '{filename}': {e}")
        return []

def save_final_results(results, name="gemini_results"):
    """Saves final results to a timestamped JSONL file."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{name}_{ts}.jsonl"
    with open(filename, 'w', encoding='utf-8') as f:
        for r in results:
            json.dump(r, f, ensure_ascii=False)
            f.write('\n')
    logging.info(f"Final results for {len(results)} questions saved to {filename}")
    return filename

# ============================================================================
# MAIN
# ============================================================================
def main():
    logging.info("Starting Gemini API Response Collector.")
    api_keys = load_api_keys()
    if not api_keys:
        return

    questions_file = input("Enter JSONL filename (default: questions_prompt.jsonl): ").strip() or "questions_prompt.jsonl"
    questions = load_questions(questions_file)
    if not questions:
        logging.error("No questions found. Exiting.")
        return

    processor = GeminiProcessor(api_key=api_keys['GEMINI_API_KEY'], max_workers=5)

    logging.info("\n--- Running a test question to verify API access ---")
    test_result = processor.process_single_question(questions[0])
    print("\nTest result:")
    print(json.dumps(test_result, ensure_ascii=False, indent=2))

    if test_result.get("error", False):
        logging.error("Test failed. Please check your API key, internet connection, and confirm model access ('gemini-1.5-flash', 'gemini-1.5-pro').")
        return
    else:
        logging.info("Test successful! API access appears to be working with the specified models.")

    confirm = input(f"\nProcess all {len(questions)} questions? (y/N): ").strip().lower()
    if confirm == "y":
        logging.info(f"Initiating full processing for {len(questions)} questions.")
        results = processor.process_questions_parallel(questions)
        final_filename = save_final_results(results, "gemini_flash_pro")
        logging.info(f"All processing complete! Final results saved to {final_filename}")
    else:
        logging.info("Processing aborted by user.")

if __name__ == "__main__":
    main()