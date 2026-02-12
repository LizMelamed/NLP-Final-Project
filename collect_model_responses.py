# collect_model_responses.py
# Send prompts (id + prompt) to OpenAI gpt-4o-mini, Google Gemini 1.5 Flash, and Anthropic Claude-3-Haiku.
# Writes three JSONL files into ./res named with the model and a timestamp.

import os
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
import re

# Optional: tqdm for nice progress bars. If not installed, we fallback to a simple loop.
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# --- Provider SDKs (install as needed) ---
# pip install openai anthropic google-generativeai
try:
    from openai import OpenAI as OpenAIClient  # openai>=1.0
except Exception:
    OpenAIClient = None

try:
    import anthropic
except Exception:
    anthropic = None

try:
    import google.generativeai as genai
except Exception:
    genai = None


# ============================================================
# Utility: IO + secrets
# ============================================================

def load_secrets(secrets_path: Path) -> dict:
    if not secrets_path.exists():
        raise FileNotFoundError(f"secrets file not found: {secrets_path}")
    with open(secrets_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def _extract_q_from_prompt(prompt: str) -> str:
    """If we ever need to rebuild prompt: extract between 'שאלה:' and 'אפשרויות:'"""
    if not prompt:
        return ""
    m = re.search(r"שאלה:(.*?)(?:אפשרויות:|$)", prompt, re.DOTALL)
    return m.group(1).strip() if m else ""


def _format_prompt_from_q_and_opts(obj: dict) -> str:
    """
    Build a standard prompt if 'prompt' is missing.
    Accepts either options (list of strings) or options_map ({letter: text}).
    """
    question = (obj.get("question") or _extract_q_from_prompt(obj.get("prompt", ""))).strip()
    letters = ["א", "ב", "ג", "ד", "ה", "ו", "ז"]

    options_text = ""
    if isinstance(obj.get("options"), list) and obj["options"]:
        opts = obj["options"]
        parts = [f"{letters[i]}. {o}" for i, o in enumerate(opts)]
        options_text = " ".join(parts)
    elif isinstance(obj.get("options_map"), dict) and obj["options_map"]:
        # keep order by Hebrew letter if possible
        order = sorted(obj["options_map"].items(), key=lambda kv: letters.index(kv[0]) if kv[0] in letters else 999)
        parts = [f"{k}. {v}" for k, v in order]
        options_text = " ".join(parts)

    if question and options_text:
        return f"שאלה: {question} אפשרויות: {options_text} בחר באות שמתאימה לתשובה הנכונה בלבד (למשל: א, ב, ג או ד)."
    elif question:
        return f"שאלה: {question}"
    else:
        # last resort: return original prompt if present
        return obj.get("prompt", "")


def iter_jsonl_only_id_prompt(path: Path):
    """
    Yield dicts with only id + prompt from JSONL.
    - id is normalized to STRING (and forced-unique if duplicates encountered)
    - prompt falls back to a well-formed prompt from question/options if missing
    """
    seen_ids = set()
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping line {i}: invalid JSON ({e}).")
                continue

            # normalize ID to string; ensure uniqueness
            raw_id = obj.get("id", i)
            # stringify safely
            sid = str(raw_id)
            if sid in seen_ids:
                sid = f"{sid}_{i}"
            seen_ids.add(sid)

            # choose prompt (fallback to building from question/options)
            prompt = (obj.get("prompt") or "").strip()
            if not prompt:
                prompt = _format_prompt_from_q_and_opts(obj).strip()

            if not prompt:
                print(f"[WARN] Skipping line {i}: empty prompt after fallback.")
                continue

            yield {"id": sid, "prompt": prompt}


def ensure_res_dir(res_dir: Path) -> None:
    res_dir.mkdir(parents=True, exist_ok=True)


def nowstamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ============================================================
# Providers
# ============================================================

def create_eval_prompt(original_prompt: str) -> str:
    """Create standardized instruction wrapper (keeps your original prompt intact)."""
    return f"""{original_prompt}

Instructions:
- If confident in answer, respond only with the correct letter (א, ב, ג, or ד)
- If not sure or don't know, write "לא יודע" instead of guessing
- Rate your confidence level from 1 to 10

Required format:
Answer: [א/ב/ג/ד] or "לא יודע"
Confidence: [1-10]"""


class OpenAIProvider:
    name = "openai_gpt-4o-mini"

    def __init__(self, api_key: str, rate_limit_delay: float = 0.12):
        if OpenAIClient is None:
            raise RuntimeError("openai package not installed (pip install openai)")
        self.client = OpenAIClient(api_key=api_key)
        self.model = "gpt-4o-mini"
        self.delay = rate_limit_delay

    def generate(self, prompt: str) -> str:
        time.sleep(self.delay)
        wrapped = create_eval_prompt(prompt)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are an expert in Talmud and Jewish law."},
                {"role": "user", "content": wrapped},
            ],
            temperature=0.0,
            max_tokens=200
        )
        return (resp.choices[0].message.content or "").strip()


class GeminiProvider:
    name = "gemini_1.5_flash"

    def __init__(self, api_key: str, rate_limit_delay: float = 0.25):
        if genai is None:
            raise RuntimeError("google-generativeai package not installed (pip install google-generativeai)")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-1.5-flash")
        self.delay = rate_limit_delay

    def generate(self, prompt: str) -> str:
        time.sleep(self.delay)
        wrapped = create_eval_prompt(prompt)
        r = self.model.generate_content(
            wrapped,
            generation_config=genai.types.GenerationConfig(
                temperature=0.0,
                max_output_tokens=200,
            ),
            tools=[],  # disable tool use
        )
        # Extract plain text robustly
        if hasattr(r, "candidates") and r.candidates:
            cand = r.candidates[0]
            if hasattr(cand, "content") and cand.content and getattr(cand.content, "parts", None):
                text = "".join(getattr(p, "text", "") for p in cand.content.parts).strip()
                return text or ""
        return (getattr(r, "text", None) or "").strip()


class AnthropicProvider:
    name = "claude-3-haiku"

    def __init__(self, api_key: str, rate_limit_delay: float = 1.3, max_retries: int = 5):
        if anthropic is None:
            raise RuntimeError("anthropic package not installed (pip install anthropic)")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = "claude-3-haiku-20240307"
        self.delay = rate_limit_delay
        self.max_retries = max_retries

    def generate(self, prompt: str) -> str:
        """
        Claude requires gentler pacing; implement retry with exponential-ish backoff + jitter.
        """
        wrapped = create_eval_prompt(prompt)
        last_err = None
        for attempt in range(self.max_retries):
            try:
                time.sleep(self.delay)  # base delay between calls
                msg = self.client.messages.create(
                    model=self.model,
                    max_tokens=200,
                    temperature=0.0,
                    messages=[{"role": "user", "content": wrapped}],
                )
                # Concatenate text parts
                parts = []
                for block in msg.content:
                    if getattr(block, "type", "") == "text":
                        parts.append(block.text)
                return "\n".join(parts).strip()
            except anthropic.RateLimitError:
                # 429 rate limit → backoff with jitter
                wait = self.delay * (attempt + 1) + random.uniform(0.3, 1.0)
                print(f"[Claude RL] rate limit. retry {attempt+1}/{self.max_retries} in {wait:.1f}s…")
                time.sleep(wait)
                last_err = "RateLimitError"
            except anthropic.APIStatusError as e:
                # transient server errors → retry
                if 500 <= getattr(e, "status_code", 500) < 600:
                    wait = self.delay * (attempt + 1) + random.uniform(0.3, 1.0)
                    print(f"[Claude 5xx] retry {attempt+1}/{self.max_retries} in {wait:.1f}s…")
                    time.sleep(wait)
                    last_err = f"APIStatusError {getattr(e,'status_code',None)}"
                    continue
                raise
            except Exception as e:
                last_err = str(e)
                break
        return f"API_ERROR: {last_err or 'Max retries exceeded'}"


# ============================================================
# Core runner
# ============================================================

def process_with_provider(provider, items, max_workers: int = 8, show_progress: bool = True):
    """
    items: list of {"id": <str>, "prompt": <str>}
    returns: list of rows with id (str), model, response, timing, ts, error flag
    """
    results = []

    def _one(item):
        qid = str(item["id"])  # keep as string consistently
        prompt = item["prompt"]
        t0 = time.time()
        try:
            text = provider.generate(prompt)
            dt = time.time() - t0
            return {
                "id": qid,
                "model": provider.name,
                "response": text,
                "generation_time": round(dt, 3),
                "timestamp": datetime.now().isoformat(),
                "error": str(text).startswith("API_ERROR")
            }
        except Exception as e:
            dt = time.time() - t0
            return {
                "id": qid,
                "model": provider.name,
                "response": f"API_ERROR: {e}",
                "generation_time": round(dt, 3),
                "timestamp": datetime.now().isoformat(),
                "error": True
            }

    # Parallel execution
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_one, it) for it in items]
        iterator = as_completed(futures)
        if show_progress and tqdm is not None:
            iterator = tqdm(iterator, total=len(futures), desc=f"{provider.name}")
        for fut in iterator:
            results.append(fut.result())

    # Keep stable order by (string) id
    results.sort(key=lambda r: r["id"])
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Collect raw model responses for prompts (id + prompt) and save separate JSONL files per model under ./res"
    )
    # Accept several spellings so run_eval can call comfortably
    parser.add_argument("--in", dest="input_path", help="Path to input JSONL")
    parser.add_argument("--input", dest="input_path_alt", help="Path to input JSONL (alias)")
    parser.add_argument("-i", dest="input_path_i", help="Path to input JSONL (alias)")
    parser.add_argument("--res-dir", default="res", help="Directory to write response files (default: res)")
    parser.add_argument("--models", nargs="+", default=["openai", "gemini", "anthropic"],
                        choices=["openai", "gemini", "anthropic"],
                        help="Which providers to call")
    parser.add_argument("--max-workers", type=int, default=8, help="Concurrency per provider (default: 8)")
    parser.add_argument("--secrets", default="secrets.json", help="Path to secrets.json (default: secrets.json)")
    parser.add_argument("--dry-run", action="store_true", help="Load and preview only first 3 prompts, no API calls")
    args = parser.parse_args()

    # Resolve input path from any of the accepted flags
    input_path = args.input_path or args.input_path_alt or args.input_path_i
    if not input_path:
        raise SystemExit("ERROR: please provide --in / --input / -i <path-to-jsonl>")
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    secrets = load_secrets(Path(args.secrets))

    # Load items (id + prompt) with normalization and fallbacks
    items = list(iter_jsonl_only_id_prompt(input_path))
    if not items:
        print("[ERR] No valid items with id+prompt found.")
        return

    if args.dry_run:
        print(f"[DRY-RUN] Loaded {len(items)} items. Showing first 3:")
        for it in items[:3]:
            print(json.dumps(it, ensure_ascii=False, indent=2))
        return

    # Init providers
    providers = []
    if "openai" in args.models:
        key = secrets.get("OPENAI_API_KEY")
        if not key:
            print("[WARN] OPENAI_API_KEY missing in secrets.json; skipping OpenAI.")
        else:
            providers.append(OpenAIProvider(key))
    if "gemini" in args.models:
        key = secrets.get("GEMINI_API_KEY")
        if not key:
            print("[WARN] GEMINI_API_KEY missing in secrets.json; skipping Gemini.")
        else:
            providers.append(GeminiProvider(key))
    if "anthropic" in args.models:
        key = secrets.get("ANTHROPIC_API_KEY")
        if not key:
            print("[WARN] ANTHROPIC_API_KEY missing in secrets.json; skipping Anthropic.")
        else:
            providers.append(AnthropicProvider(key))

    if not providers:
        print("[ERR] No providers initialized. Check --models or your secrets.json.")
        return

    res_dir = Path(args.res_dir).expanduser().resolve()
    ensure_res_dir(res_dir)
    ts = nowstamp()

    # Run each provider and write a file per model
    written_paths = []
    for p in providers:
        print(f"\n[RUN] {p.name}: {len(items)} prompts")
        rows = process_with_provider(p, items, max_workers=args.max_workers, show_progress=True)
        out_path = res_dir / f"{p.name}_{ts}.jsonl"
        write_jsonl(out_path, rows)
        written_paths.append(out_path)
        print(f"[OK] Saved {len(rows)} rows → {out_path}")

    # Summary
    print("\n=== DONE ===")
    for p in written_paths:
        print(f"- {p}")


if __name__ == "__main__":
    main()
