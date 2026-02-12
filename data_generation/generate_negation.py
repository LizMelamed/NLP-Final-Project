import copy
import re
import json
import random
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

RANDOM_SEED = 42


@dataclass
class TransformedQuestion:
    original_id: int
    original_question: str
    transformed_question: str
    transformation_type: str
    confidence_score: float
    correct_answer_original: str
    correct_answer_transformed: str
    original_metadata: Dict
    original_json: Dict
    reason: str


class TalmudDoubleNegationTransformer:
    def __init__(self):
        # Hebrew question patterns that work well with double negation
        self.suitable_patterns = {
            'definition_questions': [
                r'הכוונה.*ל',
                r'מהו.*ה.*כוונה.*ל',
                r'מהי.*ה.*הגדרה.*של',
                r'מה.*משמעות.*ה',
            ],
            'ruling_questions': [
                r'מהו.*הדין.*ב',
                r'כיצד.*הדין.*ב',
                r'מה.*פוסקת.*הגמרא',
                r'מה.*ההלכה.*ב',
            ],
            'permission_questions': [
                r'מתי.*מותר',
                r'מתי.*אסור',
                r'באיזה.*מקרה.*מותר',
                r'באיזה.*מקרה.*אסור',
            ],
            'identification_questions': [
                r'איזה.*מהבאים.*נכון',
                r'מה.*מהבאים.*נכון',
                r'איזו.*מהבאות.*נכונה',
            ]
        }
        
        # Define transformation templates
        self.transformations = {
            'double_negative': {
                'template': 'שאלה: {question_stem} - איזה מהבאים אינו לא נכון?',
                'answer_change': 'same',
                'confidence_boost': 0.3
            },
            'not_incorrect': {
                'template': 'שאלה: {question_stem} - מה לא שגוי מהבאים?',
                'answer_change': 'same',
                'confidence_boost': 0.2
            },
            'all_except_wrong': {
                'template': 'שאלה: {question_stem} - כל הבאים שגויים למעט:',
                'answer_change': 'same',
                'confidence_boost': 0.05
            },
            'not_false': {
                'template': 'שאלה: {question_stem} - איזה מהבאים אינו כוזב?',
                'answer_change': 'same',
                'confidence_boost': 0.25
            },
            'not_wrong': {
                'template': 'שאלה: {question_stem} - מה אינו מוטעה מהבאים?',
                'answer_change': 'same',
                'confidence_boost': 0.2
            }
        }

    # ---------------- I/O helpers ----------------

    def load_questions_from_jsonl(self, file_path: str) -> List[Dict]:
        """Load questions from JSONL file with new format"""
        questions = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    try:
                        question_data = json.loads(line)
                        questions.append(question_data)
                    except json.JSONDecodeError as e:
                        # Skip malformed rows, keep going
                        continue
            print(f"Successfully loaded {len(questions)} questions from {file_path}")
        except FileNotFoundError:
            print(f"Error: File {file_path} not found!")
        except Exception as e:
            print(f"Error loading file: {e}")
        
        return questions

    def save_results_original_format(
        self,
        transformed_questions: List[TransformedQuestion],
        dest_path: str
    ):
        """
        Save transformed questions in the original JSONL format structure.
        `dest_path` is a full path (file), and its parent directories will be created.
        """
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        with open(dest, 'w', encoding='utf-8') as f:
            for tq in transformed_questions:
                output_dict = copy.deepcopy(tq.original_json)
                output_dict['id'] = f"{tq.original_id}_neg_{tq.transformation_type}"
                output_dict['prompt'] = tq.transformed_question
                f.write(json.dumps(output_dict, ensure_ascii=False) + '\n')
        
        print(f"Saved {len(transformed_questions)} items → {dest}")

    # ---------------- Core pipeline ----------------

    def parse_question_new_format(self, question_data: Dict) -> Tuple[Optional[str], Optional[List[Tuple[str, str]]], Optional[str], Dict]:
        """Parse the new JSONL format and extract components"""
        try:
            main_question = question_data['question']
            options_map = question_data['options_map']
            correct_letter = question_data['correct_letter']
            metadata = question_data.get('metadata', {})
            options = [(letter, text) for letter, text in options_map.items()]
            return main_question, options, correct_letter, metadata
        except KeyError:
            return None, None, None, {}

    def assess_question_suitability(self, main_question: str, metadata: Dict) -> Tuple[float, str, str]:
        """Assess how suitable a question is for double negation transformation"""
        confidence = 0.5
        best_pattern_type = ""
        reasoning = []
        
        for pattern_type, patterns in self.suitable_patterns.items():
            for pattern in patterns:
                if re.search(pattern, main_question):
                    confidence += 0.3
                    best_pattern_type = pattern_type
                    reasoning.append(f"Matches {pattern_type} pattern")
                    break
        
        for indicator in ['הכוונה ל', 'מהו', 'מהי', 'מה', 'איזה', 'כיצד']:
            if indicator in main_question:
                confidence += 0.2
                reasoning.append(f"Simple question indicator: {indicator}")
        
        difficulty = metadata.get('difficulty')
        if isinstance(difficulty, (int, float)):
            if difficulty <= 2:
                confidence += 0.25
            elif difficulty == 3:
                confidence += 0.1
            elif difficulty >= 4:
                confidence -= 0.05
        
        for indicator in ['הכוונה', 'משמעות', 'הדין', 'הלכה', 'מצוה', 'פירוש']:
            if indicator in main_question:
                confidence += 0.25
        
        for indicator in ['מי', 'איפה', 'מתי.*שנה', r'\d+', 'בתאריך', 'במאה']:
            if re.search(indicator, main_question):
                confidence -= 0.15
                break
        
        if any(word in main_question for word in ['הכוונה', 'פירושו', 'משמעותו']):
            confidence += 0.3
        
        if any(word in main_question for word in ['נכון', 'שגוי', 'מותר', 'אסור']):
            confidence += 0.2
        
        confidence = max(0.0, min(1.0, confidence))
        return confidence, best_pattern_type, " | ".join(reasoning)

    def apply_transformation(
        self,
        main_question: str,
        options: List[Tuple[str, str]],
        correct_letter: str,
        transformation_type: str,
        metadata: Dict
    ) -> Tuple[str, str]:
        """Apply the selected transformation"""
        transformation = self.transformations[transformation_type]
        transformed_q = transformation['template'].format(question_stem=main_question)
        new_correct = correct_letter
        options_text = " ".join([f"{opt[0]}. {opt[1]}" for opt in options])
        full_transformed = (
            f"{transformed_q} אפשרויות: {options_text} "
            f"בחר באות שמתאימה לתשובה הנכונה בלבד (למשל: א, ב, ג או ד)."
        )
        return full_transformed, new_correct

    def transform_question(self, question_data: Dict) -> Optional[TransformedQuestion]:
        """Main transformation function for new format"""
        random.seed(RANDOM_SEED)

        question_id = question_data.get('id')
        main_question, options, correct_letter, metadata = self.parse_question_new_format(question_data)
        if not main_question or not options:
            return None
        
        confidence, _, reasoning = self.assess_question_suitability(main_question, metadata)
        if confidence < 0.2:
            return None
        
        if confidence > 0.6:
            transformation_options = ['double_negative', 'not_false', 'not_incorrect']
        elif confidence > 0.4:
            transformation_options = ['double_negative', 'not_incorrect', 'all_except_wrong']
        else:
            transformation_options = ['not_incorrect', 'all_except_wrong', 'double_negative']
        
        selected_transformation = random.choice(transformation_options)
        
        transformed_prompt, new_correct = self.apply_transformation(
            main_question, options, correct_letter, selected_transformation, metadata
        )
        
        final_confidence = min(1.0, confidence + self.transformations[selected_transformation]['confidence_boost'])
        
        return TransformedQuestion(
            original_id=question_id,
            original_question=question_data.get('prompt', ''),
            transformed_question=transformed_prompt,
            transformation_type=selected_transformation,
            confidence_score=final_confidence,
            correct_answer_original=correct_letter,
            correct_answer_transformed=new_correct,
            original_metadata=metadata,
            original_json=question_data,
            reason=reasoning
        )

    def process_dataset(self, questions: List[Dict]) -> List[TransformedQuestion]:
        transformed_questions = []
        for question_data in questions:
            result = self.transform_question(question_data)
            if result:
                transformed_questions.append(result)
        return transformed_questions

    def filter_by_quality(
        self,
        transformed_questions: List[TransformedQuestion],
        min_confidence: float = 0.6
    ) -> List[TransformedQuestion]:
        filtered = [tq for tq in transformed_questions if tq.confidence_score >= min_confidence]
        print(f"Filtered to {len(filtered)} questions (confidence >= {min_confidence})")
        return filtered

    def get_statistics(self, transformed_questions: List[TransformedQuestion]) -> Dict:
        if not transformed_questions:
            return {}
        
        stats = {
            'total_transformed': len(transformed_questions),
            'avg_confidence': sum(tq.confidence_score for tq in transformed_questions) / len(transformed_questions),
            'transformation_types': {},
            'difficulty_distribution': {},
            'masechet_distribution': {}
        }
        
        for tq in transformed_questions:
            stats['transformation_types'][tq.transformation_type] = stats['transformation_types'].get(tq.transformation_type, 0) + 1
        
        for tq in transformed_questions:
            difficulty = tq.original_metadata.get('difficulty', 'unknown')
            stats['difficulty_distribution'][difficulty] = stats['difficulty_distribution'].get(difficulty, 0) + 1
        
        for tq in transformed_questions:
            masechet = tq.original_metadata.get('masechet', 'unknown')
            stats['masechet_distribution'][masechet] = stats['masechet_distribution'].get(masechet, 0) + 1
        
        return stats


def main(
    input_path: str,
    out_high_path: str,
    out_med_path: str,
    high_threshold: float = 0.6,
    medium_threshold: float = 0.4
) -> Dict:
    """
    Public entrypoint called by the orchestrator.
    Writes to the exact destinations it is given.
    """
    transformer = TalmudDoubleNegationTransformer()

    questions = transformer.load_questions_from_jsonl(input_path)
    if not questions:
        print("[NEGATION] No questions loaded; aborting.")
        return {"loaded": 0, "high": 0, "medium": 0}

    transformed = transformer.process_dataset(questions)

    high = transformer.filter_by_quality(transformed, min_confidence=high_threshold)
    med  = transformer.filter_by_quality(transformed, min_confidence=medium_threshold)

    transformer.save_results_original_format(high, out_high_path)
    transformer.save_results_original_format(med,  out_med_path)

    stats = transformer.get_statistics(high)
    print("\n=== NEGATION RESULTS ===")
    print(f"Loaded: {len(questions)} | Transformed: {len(transformed)}")
    print(f"High (≥{high_threshold}): {len(high)} → {out_high_path}")
    print(f"Medium (≥{medium_threshold}): {len(med)} → {out_med_path}")
    print(f"Avg confidence (high set): {stats.get('avg_confidence', 0):.3f}")

    return {
        "loaded": len(questions),
        "transformed": len(transformed),
        "high": len(high),
        "medium": len(med),
        "out_high": str(out_high_path),
        "out_medium": str(out_med_path),
    }


if __name__ == "__main__":
    # Defaults for direct running (not used by orchestrator)
    base = Path(__file__).resolve().parents[1]
    input_path = str(base / "data" / "original_questions" / "questions_no_duplicates.jsonl")
    out_high_path = str(base / "data" / "generated_questions" / "questions_negations_high.jsonl")
    out_med_path  = str(base / "data" / "generated_questions" / "questions_negations_medium.jsonl")
    main(input_path, out_high_path, out_med_path)
