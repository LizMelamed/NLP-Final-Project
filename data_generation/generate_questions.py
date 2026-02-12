import openai
import json
import re
import time
import random
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from itertools import combinations
from difflib import SequenceMatcher

# -----------------------------
# Helpers & constants
# -----------------------------
def load_hebrew_words(text: str) -> List[str]:
    return re.findall(r'[\u0590-\u05FF]+', text)

def calculate_jaccard_similarity(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)

BASIC_HEBREW_WORDS = {
    'של', 'על', 'את', 'כל', 'אם', 'לא', 'או', 'גם', 'רק', 'כי', 'מה', 'איך',
    'היא', 'הוא', 'אני', 'אתה', 'זה', 'זו', 'כן', 'לו', 'לה', 'בו', 'בה'
}
HEBREW_NEGATION_WORDS = {'לא', 'אין', 'לעולם', 'בלי', 'חסר'}

# -----------------------------
# Rate limit wrapper
# -----------------------------
class RateLimitHandler:
    def __init__(self, base_delay: float = 1.0, max_delay: float = 60.0, max_retries: int = 5):
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.max_retries = max_retries
        self.request_count = 0
        self.last_request_time = 0
        self.min_request_interval = 1.0
    
    def wait_if_needed(self):
        current_time = time.time()
        dt = current_time - self.last_request_time
        if dt < self.min_request_interval:
            time.sleep(self.min_request_interval - dt)
        self.last_request_time = time.time()
        self.request_count += 1
    
    def handle_rate_limit(self, attempt: int) -> bool:
        if attempt >= self.max_retries:
            return False
        delay = min(self.base_delay * (2 ** attempt), self.max_delay)
        print(f"Rate limit hit. Waiting {delay:.1f}s (attempt {attempt+1}/{self.max_retries})...")
        time.sleep(delay)
        return True
    
    def make_request_with_retry(self, request_func, *args, **kwargs):
        self.wait_if_needed()
        for attempt in range(self.max_retries):
            try:
                return request_func(*args, **kwargs)
            except Exception as e:
                s = str(e).lower()
                if "rate limit" in s or "429" in s:
                    if not self.handle_rate_limit(attempt):
                        raise Exception(f"Rate limit exceeded after {self.max_retries} attempts")
                    continue
                raise
        raise Exception("Max retries exceeded")

# -----------------------------
# Quality / duplicates
# -----------------------------
class QualityMonitor:
    def __init__(self, checkpoint_interval: int = 100, quality_threshold: float = 0.3):
        self.checkpoint_interval = checkpoint_interval
        self.quality_threshold = quality_threshold
        self.rejection_rates = []
        self.similarity_scores = []
        self.concept_usage = {}
        self.temperature_adjustments = []
        self.current_temperature = 0.5
        self.baseline_temperature = 0.5
        self.max_temperature = 0.7
    
    def log_generation_attempt(self, concept: str, was_duplicate: bool, similarity_score: float):
        if concept not in self.concept_usage:
            self.concept_usage[concept] = {"attempts": 0, "successes": 0, "rejections": 0}
        self.concept_usage[concept]["attempts"] += 1
        self.similarity_scores.append(similarity_score)
        if was_duplicate:
            self.concept_usage[concept]["rejections"] += 1
        else:
            self.concept_usage[concept]["successes"] += 1
    
    def should_adjust_parameters(self, generated_count: int) -> Dict:
        if generated_count == 0 or generated_count % self.checkpoint_interval != 0:
            return {"adjust": False}
        # simple reporting hook
        return {"adjust": False}
    
    def get_quality_report(self) -> Dict:
        total_attempts = sum(d["attempts"] for d in self.concept_usage.values())
        total_successes = sum(d["successes"] for d in self.concept_usage.values())
        total_rejections = sum(d["rejections"] for d in self.concept_usage.values())
        return {
            "total_attempts": total_attempts,
            "total_successes": total_successes,
            "total_rejections": total_rejections,
            "overall_rejection_rate": total_rejections / max(total_attempts, 1),
            "average_similarity": sum(self.similarity_scores) / max(len(self.similarity_scores), 1) if self.similarity_scores else 0.0,
            "unique_concepts_used": len(self.concept_usage),
            "temperature_progression": self.temperature_adjustments
        }

def normalize_hebrew_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text.strip())
    text = re.sub(r'[^\u0590-\u05FF\s]', '', text)
    return text.strip()

def calculate_text_similarity(text1: str, text2: str) -> float:
    t1 = normalize_hebrew_text(text1)
    t2 = normalize_hebrew_text(text2)
    if t1 == t2:
        return 1.0
    c_sim = SequenceMatcher(None, t1, t2).ratio()
    w1 = set(t1.split()); w2 = set(t2.split())
    if not w1 and not w2:
        return 1.0
    if not w1 or not w2:
        return 0.0
    j = len(w1 & w2) / len(w1 | w2)
    return 0.7 * c_sim + 0.3 * j

def is_duplicate_question(new_q: str, existing: List[str], threshold: float = 0.85) -> Tuple[bool, Optional[str]]:
    best = None; best_sim = 0.0
    for q in existing:
        s = calculate_text_similarity(new_q, q)
        if s > best_sim:
            best_sim, best = s, q
        if s >= threshold:
            return True, q
    return False, best

def calculate_difficulty_score(question_text: str, options: List[str]) -> float:
    question_words = load_hebrew_words(question_text)
    unique_words = set(question_words)
    length_score = min(len(question_words) / 20.0, 1.0)
    option_lengths = [len(load_hebrew_words(o)) for o in options]
    avg_opt_len = sum(option_lengths) / max(len(option_lengths), 1) if options else 0
    option_len_score = min(avg_opt_len / 8.0, 1.0)
    complex_words = [w for w in unique_words if w not in BASIC_HEBREW_WORDS]
    vocab_complexity = len(complex_words) / max(len(unique_words), 1)
    sets = [set(load_hebrew_words(o)) for o in options]
    sim_pairs = [calculate_jaccard_similarity(a, b) for a, b in combinations(sets, 2)] if len(sets) >= 2 else [0]
    avg_sim = sum(sim_pairs)/len(sim_pairs) if sim_pairs else 0
    has_neg = 1.0 if any(w in HEBREW_NEGATION_WORDS for w in question_words) else 0.0
    score = 0.25*length_score + 0.20*option_len_score + 0.25*vocab_complexity + 0.20*avg_sim + 0.10*has_neg
    return max(0.0, min(score, 1.0))

def categorize_difficulty_level(score: float) -> int:
    if score < 0.33: return 1
    if score < 0.66: return 2
    return 3

class DuplicateChecker:
    def __init__(self, similarity_threshold: float = 0.85):
        self.similarity_threshold = similarity_threshold
        self.generated_questions: List[str] = []
        self.dup_count = 0
        self.similarity_stats = []
    def is_duplicate(self, new_q: str) -> Tuple[bool, Optional[str], float]:
        if not self.generated_questions:
            return False, None, 0.0
        dup, most_sim = is_duplicate_question(new_q, self.generated_questions, self.similarity_threshold)
        max_sim = calculate_text_similarity(new_q, most_sim) if most_sim else 0.0
        self.similarity_stats.append(max_sim)
        if dup:
            self.dup_count += 1
            return True, most_sim, max_sim
        return False, most_sim, max_sim
    def add_question(self, q: str) -> bool:
        dup, _, _ = self.is_duplicate(q)
        if not dup:
            self.generated_questions.append(q)
            return True
        return False
    def get_stats(self) -> Dict:
        avg = sum(self.similarity_stats)/len(self.similarity_stats) if self.similarity_stats else 0.0
        return {
            "total_questions": len(self.generated_questions),
            "duplicates_rejected": self.dup_count,
            "average_similarity": round(avg, 3),
            "max_similarity": round(max(self.similarity_stats), 3) if self.similarity_stats else 0,
            "similarity_threshold": self.similarity_threshold
        }

# -----------------------------
# Data classes
# -----------------------------
@dataclass
class ConceptPlan:
    main_concept: str
    definition: str
    related_concepts: List[str]
    distractor_patterns: List[str]
    difficulty_markers: List[str]
    masechet: str
    daf: str
    question_types: List[str]
    source: str = "extracted"

@dataclass
class GeneratedQuestion:
    question_text: str
    options: List[str]
    correct_index: int
    correct_answer: str
    correct_letter: str
    options_mapping: Dict[str, str]
    difficulty_score: float
    difficulty_level: int
    metadata: Dict
    formatted_prompt: str

# -----------------------------
# Concept rotator
# -----------------------------
class ConceptRotator:
    def __init__(self, concepts: List, max_uses_per_concept: int = 15):
        self.concepts = concepts
        self.max_uses_per_concept = max_uses_per_concept
        self.concept_usage = {i: 0 for i in range(len(concepts))}
        self.current_index = 0
        self.rotation_count = 0
    def get_next_concept(self) -> Optional[Tuple[int, ConceptPlan]]:
        if not self.concepts:
            return None
        attempts = 0
        while attempts < len(self.concepts):
            if self.concept_usage[self.current_index] < self.max_uses_per_concept:
                idx = self.current_index
                c = self.concepts[idx]
                self.concept_usage[idx] += 1
                self.current_index = (self.current_index + 1) % len(self.concepts)
                if self.current_index == 0:
                    self.rotation_count += 1
                return idx, c
            self.current_index = (self.current_index + 1) % len(self.concepts)
            attempts += 1
        return None
    def get_usage_stats(self) -> Dict:
        total = sum(self.concept_usage.values())
        exhausted = sum(1 for n in self.concept_usage.values() if n >= self.max_uses_per_concept)
        return {
            "total_concepts": len(self.concepts),
            "rotation_count": self.rotation_count,
            "exhausted_concepts": exhausted,
            "average_uses_per_concept": total / len(self.concepts) if self.concepts else 0
        }

# -----------------------------
# Hardness gate (optional)
# -----------------------------
class HardnessGate:
    def __init__(self, client: openai.OpenAI, model: str = "gpt-4.1-nano"):
        self.client = client
        self.model = model
    def judge(self, question_text: str, options: List[str]) -> Tuple[Optional[int], float]:
        letters = ["א", "ב", "ג", "ד"]
        stem = f"שאלה: {question_text}\nאפשרויות:\n" + "\n".join([f"{l}. {o}" for l,o in zip(letters, options)]) + \
               "\nענה רק באות (א/ב/ג/ד) ובטענת ביטחון באחוזים (0-100)."
        try:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "אתה בוחן. ענה רק באות ובאחוז ביטחון."},
                    {"role": "user", "content": stem}
                ],
                temperature=0.0,
                max_tokens=20
            )
            out = r.choices[0].message.content.strip()
            m = re.search(r'([אבגד]).*?(\d{1,3})', out)
            if not m: return None, 0.0
            letter = m.group(1); conf = min(100.0, float(m.group(2)))
            idx = letters.index(letter)
            return idx, conf/100.0
        except Exception:
            return None, 0.0
    def too_easy(self, predicted_idx: Optional[int], gold_idx: int, confidence: float, conf_threshold: float = 0.45) -> bool:
        return (predicted_idx is not None) and (predicted_idx == gold_idx) and (confidence >= conf_threshold)

# -----------------------------
# Main generator
# -----------------------------
class TalmudQuestionGenerator:
    def __init__(self, api_key: str, model: str = "gpt-4o"):
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model
        self.extracted_plans = []
        self.hardness_gate = HardnessGate(self.client, model="gpt-4.1-nano")
        self.rate_limiter = RateLimitHandler()
        self.quality_monitor = QualityMonitor()

    @staticmethod
    def to_dict(q: GeneratedQuestion) -> Dict:
        """Convert a GeneratedQuestion into the uniform schema your mixer expects."""
        return {
            "id": q.metadata["id"],
            "metadata": {
                "difficulty": q.difficulty_level,
                "difficulty_score": round(q.difficulty_score, 3),
                "masechet": q.metadata.get("masechet", ""),
                "daf": q.metadata.get("daf", "")
            },
            "question": q.question_text,
            "options": q.options,
            "options_map": q.options_mapping,
            "correct_index": q.correct_index,
            "correct_letter": q.correct_letter,
            "correct_answer": q.correct_answer,
            "prompt": q.formatted_prompt
        }

    def extract_concept_plan(self, existing_question: Dict) -> Optional[ConceptPlan]:
        options = existing_question.get("options", []) or []
        correct_index = existing_question.get("correct_index", 0)
        incorrect_options = [o for i, o in enumerate(options) if i != correct_index]
        correct_answer = existing_question.get("correct_answer") or (options[correct_index] if options and correct_index < len(options) else "")
        md = existing_question.get("metadata", {})
        masechet = md.get("masechet", ""); daf = md.get("daf", "")
        extraction_prompt = f"""אתה מומחה בתלמוד המבצע ניתוח עמוק של שאלות לימוד.

שאלה לניתוח:
שאלה: {existing_question.get("question", "")}
תשובה נכונה: {correct_answer}
אפשרויות שגויות: {', '.join(incorrect_options)}
מסכת: {masechet}

החזר JSON:
{{
    "main_concept": "המושג המרכזי שהשאלה בוחנת",
    "definition": "הגדרה הלכתית מדויקת ומלאה",
    "related_concepts": ["מושג קשור 1", "מושג קשור 2", "מושג קשור 3"],
    "distractor_patterns": ["דפוס 1", "דפוס 2", "דפוס 3"],
    "difficulty_markers": ["גורם 1","גורם 2"],
    "masechet": "{masechet}",
    "daf": "{daf}",
    "question_types": ["הגדרה", "יישום", "השוואה"]
}}"""
        try:
            def make_extraction_request():
                return self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system","content": "השב JSON תקני בלבד."},
                        {"role": "user","content": extraction_prompt}
                    ],
                    temperature=0.1,
                    max_tokens=800
                )
            response = self.rate_limiter.make_request_with_retry(make_extraction_request)
            text = response.choices[0].message.content.strip()
            m = re.search(r'\{.*\}', text, re.DOTALL)
            if not m: return None
            data = json.loads(m.group()); data["source"] = "existing_question"
            return ConceptPlan(**data)
        except Exception as e:
            print(f"Error extracting concept plan: {e}")
            return None

    def create_formatted_prompt(self, question: str, options: List[str], correct_letter: str) -> str:
        letters = ["א","ב","ג","ד"]
        formatted_options = " ".join([f"{l}. {o}" for l, o in zip(letters, options)])
        return f"שאלה: {question} אפשרויות: {formatted_options} בחר באות שמתאימה לתשובה הנכונה בלבד (למשל: א, ב, ג או ד)."

    def generate_question_from_plan(self, concept_plan: ConceptPlan, target_difficulty: int,
                                    question_type: str = "הגדרה", temperature: float = 0.3,
                                    extra_constraints: str = "") -> Optional[GeneratedQuestion]:
        prompt_opener = "צור שאלה תלמודית מקצועית"
        generation_prompt = f"""{prompt_opener} על בסיס התכנון:

מושג מרכזי: {concept_plan.main_concept}
הגדרה: {concept_plan.definition}
מושגים קשורים: {', '.join(concept_plan.related_concepts)}
דפוסי הטעיה: {', '.join(concept_plan.distractor_patterns)}
מקור: {concept_plan.source}

דרישות:
- סוג השאלה: {question_type}
- רמת קושי: {target_difficulty}
- 4 אפשרויות דומות באורך ובתחביר; 3 כמעט-נכונות
- הימנע מרמזים כמו "נכון/הנכונה"
- אל תוסיף פרטים שלא קיימים במקורות

JSON:
{{
  "question": "נוסח קונקרטי",
  "options": ["אפשרות א","אפשרות ב","אפשרות ג","אפשרות ד"],
  "correct_index": 0
}}"""
        if extra_constraints:
            generation_prompt += f"\n\nהגבלות נוספות: {extra_constraints}"
        try:
            def make_generation_request():
                return self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system","content": f"אתה מומחה בתלמוד. השב JSON תקני בלבד."},
                        {"role": "user","content": generation_prompt}
                    ],
                    temperature=temperature,
                    max_tokens=600
                )
            r = self.rate_limiter.make_request_with_retry(make_generation_request)
            text = r.choices[0].message.content.strip()
            m = re.search(r'\{.*\}', text, re.DOTALL)
            if not m: return None
            data = json.loads(m.group())
            question = data["question"]; options = data["options"]; idx = int(data["correct_index"])
            diff_score = calculate_difficulty_score(question, options)
            level = categorize_difficulty_level(diff_score)
            letters = ["א","ב","ג","ד"]
            correct_letter = letters[idx]
            return GeneratedQuestion(
                question_text=question,
                options=options,
                correct_index=idx,
                correct_answer=options[idx],
                correct_letter=correct_letter,
                options_mapping={"א":options[0],"ב":options[1],"ג":options[2],"ד":options[3]},
                difficulty_score=diff_score,
                difficulty_level=level,
                metadata={
                    "id": 0,
                    "target_difficulty": target_difficulty,
                    "actual_difficulty": level,
                    "masechet": concept_plan.masechet,
                    "daf": concept_plan.daf,
                    "concept": concept_plan.main_concept,
                    "question_type": question_type,
                    "source": concept_plan.source,
                    "temperature_used": temperature
                },
                formatted_prompt=self.create_formatted_prompt(question, options, correct_letter)
            )
        except Exception as e:
            print(f"Error generating question from plan: {e}")
            return None

    def generate_question_dataset(self, existing_questions: List[Dict], target_count: int = 150,
                                  masechet_filter: Optional[str] = None,
                                  similarity_threshold: float = 0.85) -> List[GeneratedQuestion]:
        print(f"Starting production dataset generation (target: {target_count} questions)")
        print(f"Duplicate detection enabled (similarity threshold: {similarity_threshold})")
        duplicate_checker = DuplicateChecker(similarity_threshold)
        concept_plans: List[ConceptPlan] = []

        print("Phase 1: Extracting concept plans from existing questions")
        filtered = existing_questions if not masechet_filter else [
            q for q in existing_questions if q.get("metadata", {}).get("masechet") == masechet_filter
        ]
        for q in filtered:
            plan = self.extract_concept_plan(q)
            if plan:
                concept_plans.append(plan)
        print(f"Phase 1 complete: {len(concept_plans)} plans extracted")

        if not concept_plans:
            raise ValueError("No concept plans available for generation!")

        rotator = ConceptRotator(concept_plans, max_uses_per_concept=12)
        generated: List[GeneratedQuestion] = []
        attempts = 0
        max_attempts = target_count * 8
        difficulty_pool = [2, 2, 3, 3, 3]
        qtype_pool = {1:["הגדרה","יישום"], 2:["הגדרה","יישום","השוואה"], 3:["יישום","השוואה","ניתוח"]}

        while len(generated) < target_count and attempts < max_attempts:
            nxt = rotator.get_next_concept()
            if not nxt:
                print("All concepts exhausted!"); break
            _, plan = nxt
            _ = self.quality_monitor.should_adjust_parameters(len(generated))
            diff = random.choice(difficulty_pool)
            types = plan.question_types if plan.question_types else qtype_pool.get(diff, ["הגדרה"])
            qtype = random.choice(types[:2] + qtype_pool.get(diff, ["הגדרה"]))
            attempts += 1
            gq = self.generate_question_from_plan(plan, diff, qtype, self.quality_monitor.current_temperature)
            if not gq:
                continue

            judge_idx, judge_conf = self.hardness_gate.judge(gq.question_text, gq.options)
            if self.hardness_gate.too_easy(judge_idx, gq.correct_index, judge_conf):
                tougher = self.generate_question_from_plan(
                    concept_plan=plan, target_difficulty=3,
                    question_type=random.choice(["השוואה","יישום","ניתוח"]),
                    temperature=min(self.quality_monitor.current_temperature + 0.1, self.quality_monitor.max_temperature),
                    extra_constraints=("הקשֵה את השאלה: מסיחים כדעות דחויות סבירות; שינוי דק בהיקף/תנאי; "
                                      "שמור דמיון באורך ובתחביר בין כל האפשרויות.")
                )
                if not tougher:
                    continue
                judge_idx2, judge_conf2 = self.hardness_gate.judge(tougher.question_text, tougher.options)
                if self.hardness_gate.too_easy(judge_idx2, tougher.correct_index, judge_conf2):
                    continue
                gq = tougher

            dup, _, sim = duplicate_checker.is_duplicate(gq.question_text)
            self.quality_monitor.log_generation_attempt(plan.main_concept, dup, sim)
            if dup:
                continue

            duplicate_checker.add_question(gq.question_text)
            gq.metadata["id"] = len(generated) + 88000
            generated.append(gq)

        self.extracted_plans = concept_plans
        return generated

    # legacy exporter (kept for CLI)
    def export_dataset(self, questions: List[GeneratedQuestion], output_filename: str):
        if not output_filename.endswith('.jsonl'):
            output_filename = output_filename.replace('.json', '.jsonl')
        with open(output_filename, 'w', encoding='utf-8') as f:
            for q in questions:
                f.write(json.dumps(self.to_dict(q), ensure_ascii=False) + '\n')
        print(f"Dataset exported: {len(questions)} questions saved to {output_filename}")

    def generate_statistics(self, questions: List[GeneratedQuestion]) -> Dict:
        n = len(questions)
        diff = {1:0,2:0,3:0}
        for q in questions: diff[q.difficulty_level]+=1
        sources = {}
        for q in questions:
            s = q.metadata.get("source","unknown")
            sources[s] = sources.get(s,0)+1
        uniq_concepts = set(q.metadata.get("concept","") for q in questions)
        avg = sum(q.difficulty_score for q in questions)/n if n>0 else 0
        return {
            "total_questions": n,
            "difficulty_distribution": diff,
            "source_distribution": sources,
            "unique_concepts_count": len(uniq_concepts),
            "average_difficulty_score": round(avg,3),
            "concept_plans_used": len(self.extracted_plans),
        }

# -----------------------------
# Public API used by orchestrator
# -----------------------------
def load_api_key_from_secrets() -> Optional[str]:
    try:
        with open('secrets.json', 'r', encoding='utf-8') as f:
            s = json.load(f)
        return s.get('openai_api_key') or s.get('OPENAI_API_KEY')
    except Exception:
        return None

def load_questions_from_file(filename: str) -> List[Dict]:
    qs: List[Dict] = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            if filename.endswith('.jsonl'):
                for i, line in enumerate(f,1):
                    line = line.strip()
                    if not line: continue
                    try:
                        qs.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"Error parsing line {i}: {e}")
            else:
                qs = json.load(f)
    except Exception as e:
        print(f"Error loading file {filename}: {e}")
    print(f"Successfully loaded {len(qs)} questions from {filename}")
    return qs

def run_generation_pipeline(
    input_questions: List[Dict],
    target_count: int = 150,
    export_path: Optional[str] = None,
) -> Tuple[List[Dict], Dict]:
    """
    Main execution pipeline used by the orchestrator.
    Returns a list of DICTS in the standard schema (ready to be merged into examples.jsonl).
    If export_path is provided, also writes a standalone JSONL there (legacy/optional).
    """
    api_key = load_api_key_from_secrets()
    if not api_key:
        raise ValueError("OpenAI API key not found in secrets.json")

    generator = TalmudQuestionGenerator(api_key, model="gpt-4o")

    generated = generator.generate_question_dataset(
        existing_questions=input_questions,
        target_count=target_count,
        masechet_filter=None
    )

    # Convert to dicts in your uniform schema
    dicts = [generator.to_dict(q) for q in generated]

    # Optional export (kept for CLI parity)
    if export_path:
        with open(export_path, 'w', encoding='utf-8') as f:
            for row in dicts:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f"[LLM] Optional export written → {export_path}")

    stats = generator.generate_statistics(generated)
    print("\nDataset Statistics:")
    print(f"Total questions generated: {stats['total_questions']}")
    print(f"Difficulty distribution: {stats['difficulty_distribution']}")
    print(f"Source distribution: {stats['source_distribution']}")
    print(f"Unique concepts: {stats['unique_concepts_count']}")
    print(f"Average difficulty score: {stats['average_difficulty_score']}")

    return dicts, stats

# -----------------------------
# CLI (manual run)
# -----------------------------
if __name__ == "__main__":
    print("=== Talmudic Question Generator ===")
    filename = input("Enter JSON/JSONL filename containing your questions: ").strip()
    qs = load_questions_from_file(filename)
    if not qs:
        print("Error: No questions loaded!"); exit(1)
    target_size = int(input("Target number of questions to generate (default 150): ") or 150)
    # When run directly, keep the legacy separate export file:
    out_path = "advanced_questions_dataset.jsonl"
    dicts, stats = run_generation_pipeline(
        input_questions=qs,
        target_count=target_size,
        export_path=out_path,        # CLI keeps writing the separate file
    )
    print(f"\nGeneration completed. Also wrote: {out_path}")
