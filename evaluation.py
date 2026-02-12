# evaluation.py
# Core evaluation logic (no file I/O, no CLI)

import re
from typing import Dict, Any, Tuple, Optional, List


def extract_confidence(response_text: str) -> int:
    """Extract confidence score (1–10) from a model response string."""
    if not response_text:
        return 0

    confidence_patterns = [
        # Hebrew
        r'ביטחון:\s*(\d+)',
        r'ביטחון\s*(\d+)',
        r'רמת ביטחון:\s*(\d+)',
        r'ביטחון:\s*(\d+)/10',
        r'רמת הביטחון:\s*(\ד+)',
        r'ביטחון\s*-\s*(\d+)',
        # English
        r'confidence:\s*(\d+)',
        r'confidence\s*(\d+)',
        r'confidence:\s*(\d+)/10',
        r'confidence\s*-\s*(\d+)',
        r'certainty:\s*(\d+)',
    ]

    for pattern in confidence_patterns:
        m = re.search(pattern, response_text, re.IGNORECASE)
        if m:
            try:
                v = int(m.group(1))
                if 1 <= v <= 10:
                    return v
            except ValueError:
                continue

    # context heuristic
    ctx = r'(?:confidence|ביטחון|certainty).*?(\b[1-9]\b|10)'
    m = re.search(ctx, response_text, re.IGNORECASE)
    if m:
        return int(m.group(1))

    # last resort: any 1–10 in text
    nums = re.findall(r'\b([1-9]|10)\b', response_text)
    if nums:
        return int(nums[-1])

    return 0


def parse_model_response(response_text: Optional[str]) -> Tuple[str, Optional[str], int]:
    """
    Parse a raw response and return (grade, answer_letter, confidence_1_to_10).
    grade in {"correct","incorrect","not_attempted","error"}.
    """
    if not response_text or response_text.startswith(("API_ERROR", "PROCESSING_ERROR")):
        return "error", None, 0

    txt = response_text.strip()

    # explicit not-attempted phrases
    not_attempted = [
        r'לא יודע', r'איני יודע', r'אני לא יודע', r'אינני בטוח', r'לא בטוח',
        r'קשה לי לענות', r'אין לי מספיק מידע', r'לא ברור לי', r'צריך עוד מידע',
        r'אין תשובה', r'לא יכול לענות', r'לא אענה', r'מסרב לענות',
        r"I don't know", r"I'm not sure", r'uncertain', r'unable to answer',
        r"can't determine", r'need more information', r'cannot answer',
        r'not confident enough', r'insufficient information'
    ]
    for pat in not_attempted:
        if re.search(pat, txt, re.IGNORECASE):
            return "not_attempted", None, extract_confidence(txt)

    # answer letter patterns (Hebrew)
    answer_patterns = [
        r'תשובה:\s*([אבגד])', r'התשובה:\s*([אבגד])', r'התשובה הנכונה:\s*([אבגד])',
        r'האות:\s*([אבגד])', r'בוחר באות:\s*([אבגד])', r'תשובה\s*([אבגד])',
        r'([אבגד])\s*-\s*ביטחון',
        # English variants (still expecting א/ב/ג/ד)
        r'answer:\s*([אבגד])', r'response:\s*([אבגד])', r'letter:\s*([אבגד])',
        r'option:\s*([אבגד])',
        # loose
        r'^([אבגד])\s*[-.]', r'^([אבגד])\s*$', r'\b([אבגד])\b(?=\s*$)',
    ]

    answer = None
    for pat in answer_patterns:
        m = re.search(pat, txt, re.MULTILINE | re.IGNORECASE)
        if m:
            answer = m.group(1)
            break

    if answer is None:
        letters = re.findall(r'[אבגד]', txt)
        if len(letters) == 1:
            answer = letters[0]
        elif len(letters) > 1:
            return "not_attempted", None, extract_confidence(txt)

    conf = extract_confidence(txt)

    if answer and answer in ['א', 'ב', 'ג', 'ד']:
        hedging = [
            r'אולי', r'יכול להיות', r'נראה לי', r'אני חושב',
            r'לא בטוח אבל', r'אני מניח', r'כנראה',
            r'probably', r'maybe', r'I think', r'not sure but',
            r'might be', r'could be', r'seems like', r'appears to be'
        ]
        for pat in hedging:
            if re.search(pat, txt, re.IGNORECASE):
                return "incorrect", answer, conf or 0
        return "correct", answer, conf or 0

    return "not_attempted", None, conf or 0


def evaluate_responses(
    ground_truth: Dict[int, str],
    model_responses: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compare parsed model responses (already structured) to ground-truth letters.
    Returns a results dict with metrics + per-item details. Pure function.
    """
    common_ids = set(ground_truth.keys()) & set(model_responses.keys())
    if not common_ids:
        return {
            'total_questions': 0,
            'correct': 0, 'incorrect': 0, 'not_attempted': 0, 'errors': 0,
            'perfect_match': 0,
            'overall_correct': 0.0, 'correct_given_attempted': 0.0,
            'f_score': 0.0, 'attempt_rate': 0.0,
            'avg_confidence': 0.0, 'avg_generation_time': 0.0,
            'details': []
        }

    results = {
        'total_questions': len(common_ids),
        'correct': 0,
        'incorrect': 0,
        'not_attempted': 0,
        'errors': 0,
        'perfect_match': 0,
        'details': []
    }
    confs: List[int] = []
    gen_times: List[float] = []

    for qid in common_ids:
        gt = ground_truth[qid]
        resp = model_responses[qid]

        grade = resp.get('grade')
        ans = resp.get('answer')
        conf = int(resp.get('confidence') or 0)

        if grade == 'error':
            results['errors'] += 1
            is_correct = False
            final_grade = 'error'
        elif grade == 'not_attempted':
            results['not_attempted'] += 1
            is_correct = False
            final_grade = 'not_attempted'
        elif ans == gt:
            results['correct'] += 1
            results['perfect_match'] += 1
            is_correct = True
            final_grade = 'correct'
        else:
            results['incorrect'] += 1
            is_correct = False
            final_grade = 'incorrect'

        if conf > 0:
            confs.append(conf)
        gt_time = resp.get('generation_time', 0) or 0
        if gt_time > 0:
            gen_times.append(float(gt_time))

        # Store a compact detail row
        raw = resp.get('raw_response', '') or ''
        if len(raw) > 100:
            raw = raw[:100] + '...'

        results['details'].append({
            'id': qid,
            'ground_truth': gt,
            'predicted_answer': ans,
            'grade': final_grade,
            'confidence': conf,
            'is_correct': is_correct,
            'raw_response': raw
        })

    valid_attempts = results['correct'] + results['incorrect']
    tq = results['total_questions'] or 1

    overall = results['correct'] / tq
    cga = results['correct'] / valid_attempts if valid_attempts > 0 else 0.0
    fscore = (2 * overall * cga / (overall + cga)) if (overall + cga) > 0 else 0.0
    attempt_rate = valid_attempts / tq
    avg_conf = (sum(confs) / len(confs)) if confs else 0.0
    avg_time = (sum(gen_times) / len(gen_times)) if gen_times else 0.0

    results.update({
        'overall_correct': overall,
        'correct_given_attempted': cga,
        'f_score': fscore,
        'attempt_rate': attempt_rate,
        'avg_confidence': avg_conf,
        'avg_generation_time': avg_time,
    })
    return results
