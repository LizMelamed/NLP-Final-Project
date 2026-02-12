import os
import re
import json
import html
import random
from itertools import combinations
from collections import defaultdict

HEBREW_LETTERS = ['א', 'ב', 'ג', 'ד']
LETTER_TO_INDEX = {l: i for i, l in enumerate(HEBREW_LETTERS)}

# ---------------------------
# Text normalization helpers
# ---------------------------

def normalize_hebrew(text):
    """Fix broken HTML entities, decode, clean whitespace, and use Hebrew quotes."""
    if not text:
        return text
    # Fix common broken entities missing semicolons
    text = re.sub(r"&quot(?!;)", "&quot;", text)
    text = re.sub(r"&#34(?!;)", "&#34;", text)
    text = re.sub(r"&apos(?!;)", "&apos;", text)
    text = re.sub(r"&#39(?!;)", "&#39;", text)
    text = re.sub(r"&amp(?!;)", "&amp;", text)
    text = re.sub(r"&nbsp(?!;)", "&nbsp;", text)

    # Decode HTML entities
    text = html.unescape(text)

    # Remove NBSP, RTL marks, tabs, carriage returns
    text = text.replace("\xa0", " ").replace("\u200f", "")
    text = text.replace("\t", " ").replace("\r", " ")

    # Remove leading stray '?' or �
    text = re.sub(r"^[\?\uFFFD]+\s*", "", text)

    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Replace ASCII quotes/apostrophes with Hebrew versions
    text = text.replace('"', '״').replace("'", "׳")
    return text


def strip_letter_prefix(raw):
    """Remove א./ב./ג./ד. style prefixes from answer text."""
    m = re.match(r'^[א-ד]\s*[\.\-)\]]\s*(.*)$', (raw or "").strip())
    return m.group(1).strip() if m else (raw or "").strip()

def build_prompt(question_text, options_map):
    """Render a single-line prompt with clean letter prefixes from options_map."""
    clean_map = {l: strip_letter_prefix((options_map.get(l) or "").strip())
                 for l in HEBREW_LETTERS}
    options_str = " ".join(f"{l}. {clean_map[l]}" for l in HEBREW_LETTERS)
    return (
        f"שאלה: {question_text} "
        f"אפשרויות: {options_str} "
        "בחר באות שמתאימה לתשובה הנכונה בלבד (למשל: א, ב, ג או ד)."
    )

# ---------------------------
# Difficulty estimator (rule-based)
# ---------------------------

BASIC_WORDS = {"של", "על", "עם", "הוא", "היא", "זה", "זו", "או", "אם", "כן", "לא", "כל", "מה", "מי", "איך", "כאשר"}
NEGATION_WORDS = {"לא", "אף", "אין", "בלי"}
HEB_WORD_RE = re.compile(r"[\u0590-\u05FF]+")

def _he_words(txt):
    return HEB_WORD_RE.findall(txt or "")

def _jaccard(a, b):
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)

def estimate_difficulty_score(question_text, options):
    """
    Heuristic difficulty score in [0,1]. Higher = harder.
    """
    q_words = _he_words(question_text)
    q_unique = set(q_words)

    # 1) Question length (cap at ~20 words)
    len_score = min(len(q_words) / 20.0, 1.0)

    # 2) Average option length (cap at ~8 words)
    opt_lengths = [len(_he_words(o)) for o in options]
    avg_opt_len = (sum(opt_lengths) / max(len(opt_lengths), 1)) if options else 0
    opt_len_score = min(avg_opt_len / 8.0, 1.0)

    # 3) Rare-word ratio (unique words not in a tiny basic list)
    non_basic = [w for w in q_unique if w not in BASIC_WORDS]
    rare_ratio = len(non_basic) / max(len(q_unique), 1)

    # 4) Option similarity (harder if options are similar)
    opt_sets = [set(_he_words(o)) for o in options]
    pair_sims = [_jaccard(a, b) for a, b in combinations(opt_sets, 2)] if len(opt_sets) >= 2 else [0]
    sim_score = sum(pair_sims) / len(pair_sims)

    # 5) Negation presence
    neg_score = 1.0 if any(w in NEGATION_WORDS for w in q_words) else 0.0

    # Weighted sum (tune as you like)
    score = (
        0.25 * len_score +
        0.20 * opt_len_score +
        0.25 * rare_ratio +
        0.20 * sim_score +
        0.10 * neg_score
    )
    return max(0.0, min(score, 1.0))

def bucket_difficulty_level(score):
    """Return 1(easy), 2(medium), 3(hard) from a 0..1 score."""
    if score < 0.33:
        return 1
    if score < 0.66:
        return 2
    return 3

# ---------------------------
# Metadata extraction
# ---------------------------

# Keep EXACT canonical names if they appear anywhere in the title
CANON_MASECHET = ["בא-קמא", "סוכה", "יבמות", "כתובות", "קידושין","בבא-בתרא"]

def clean_masechet(raw):
    """
    Return a canonical masechet if it appears in 'raw'.
    Otherwise return the trimmed raw (still normalized outside) or None.
    """
    if not raw:
        return None
    txt = raw.strip()
    for token in CANON_MASECHET:
        if token in txt:
            return token
    # Otherwise, trim trailing 'פרק ...' etc.
    txt = re.sub(r'\s+פרק\b.*$', '', txt).strip()
    txt = txt.strip(' ,')
    return txt or None


def _extract_topic_fields(content):
    """
    Try to read masechet + daf from either lblTitle or bcTitle.
    - Prefer full 'מסכת <masechet> דף <daf>'
    - If no 'דף', still return 'masechet' using a fallback
    """
    def parse_topic(txt):
        t = normalize_hebrew(txt or "")
        # Only keep the part before the author after a slash (e.g., '... / הראל שפירא')
        t = t.split('/', 1)[0].strip()

        # Full pattern: 'מסכת <masechet> דף <daf>'
        m_full = re.search(r'מסכת\s+(.+?)\s+דף\s+([^\s/]+)', t)
        if m_full:
            m_raw = m_full.group(1).strip()
            daf = m_full.group(2).strip()
            masechet = clean_masechet(m_raw)
            return masechet, daf

        # Fallback: 'מסכת <masechet> ...' without daf
        m_only = re.search(r'מסכת\s+(.+)$', t)
        if m_only:
            m_raw = m_only.group(1).strip()
            m_raw = re.split(r'\s+דף\b|\s+פרק\b|[,;:()]+', m_raw)[0].strip()
            masechet = clean_masechet(m_raw)
            return masechet, None

        return None, None

    # Try lblTitle
    m1 = re.search(r'id="ContentPlaceHolderMain_lblTitle"[^>]*>(.*?)</span>', content, re.DOTALL)
    if m1:
        masechet, daf = parse_topic(m1.group(1))
        if masechet:
            return masechet, daf

    # Try breadcrumb current title
    m2 = re.search(r'id="ContentPlaceHolderMain_bcTitle"[^>]*>(.*?)</a>', content, re.DOTALL)
    if m2:
        masechet, daf = parse_topic(m2.group(1))
        if masechet:
            return masechet, daf

    return None, None


def _extract_correct_from_span(content):
    """Optional: if page shows 'תשובה א/1' visibly (original order), we could cross-check."""
    m = re.search(r'id="(?:ContentPlaceHolderMain|MainContent|ContentPlaceHolder1)_lblCorrect"[^>]*>(.*?)</span>', content, re.DOTALL)
    if not m:
        return None
    text = normalize_hebrew(m.group(1))
    m_num = re.search(r'תשובה\s*([1-4])', text)
    if m_num:
        return int(m_num.group(1)) - 1
    m_let = re.search(r'תשובה\s*([אבגד])', text)
    if m_let:
        return LETTER_TO_INDEX.get(m_let.group(1))
    return None

# ---------------------------
# Core extractor (VERIFY by correct ID, then shuffle)
# ---------------------------

def extract_from_html_file(filepath, rng=None, debug=False):
    """
    Parse a single saved HTML file, extract all questions, verify correct answer by ID from Question(...),
    then randomly place the correct answer among א/ב/ג/ד, returning a list of dicts.
    """
    if rng is None:
        rng = random

    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    masechet, daf = _extract_topic_fields(content)

    # Embedded JS patterns like:
    # arrQ[countQ++]=new Question(143,"...",577,[ new Answer(577,"..."), new Answer(578,"..."), ... ]);
    question_pattern = r'new Question\((\d+),"(.*?)",(\d+),\[(.*?)\]\);'
    answer_pattern   = r'new Answer\((\d+),"(.*?)"\)'

    questions = []

    for qid, qtext, correct_id_raw, answers_block in re.findall(question_pattern, content, re.DOTALL):
        qtext = normalize_hebrew(qtext)
        try:
            correct_id = int(correct_id_raw)
        except Exception:
            correct_id = None

        # Parse answers & collect their IDs and texts
        raw_answers = re.findall(answer_pattern, answers_block)
        if len(raw_answers) != 4:
            if debug:
                print(f"[WARN] qid={qid}: expected 4 answers, got {len(raw_answers)} — skipping.")
            continue

        option_tuples = []  # (aid:int, text:str, is_correct:bool)
        for (aid_str, atext) in raw_answers:
            aid = int(aid_str)
            atext = strip_letter_prefix(normalize_hebrew(atext))
            is_correct = (aid == correct_id)  # VERIFY by matching the Answer's ID to Question's correct_id
            option_tuples.append([aid, atext, is_correct])

        # If for some reason no match was found, fallback: site often has correct as first
        if not any(flag for _, _, flag in option_tuples):
            if debug:
                print(f"[WARN] qid={qid}: no answer matched correct_id={correct_id}; defaulting first as correct.")
            option_tuples[0][2] = True

        # Shuffle while tracking correctness flag
        rng.shuffle(option_tuples)

        # Rebuild outputs
        options = [text for (_aid, text, _flag) in option_tuples]
        try:
            correct_index = next(i for i, (_aid, _text, flag) in enumerate(option_tuples) if flag)
        except StopIteration:
            correct_index = 0

        correct_letter = HEBREW_LETTERS[correct_index]
        correct_answer = options[correct_index]
        options_map = {letter: opt for letter, opt in zip(HEBREW_LETTERS, options)}

        # Optional cross-check (original order vs ID)
        span_idx = _extract_correct_from_span(content)
        if debug and span_idx is not None:
            orig_ids = [int(aid) for (aid, _txt) in raw_answers]
            try:
                orig_idx_by_id = orig_ids.index(correct_id) if correct_id is not None else None
            except ValueError:
                orig_idx_by_id = None
            if orig_idx_by_id is not None and orig_idx_by_id != span_idx:
                print(f"[WARN] qid={qid}: span-correct={span_idx} disagrees with correct_id position={orig_idx_by_id}")

        # Build the prompt (single line)
        prompt = build_prompt(qtext, options_map)

        # ---- Difficulty scoring: write into metadata['difficulty'] as 1/2/3 ----
        diff_score = estimate_difficulty_score(qtext, options)
        diff_level = bucket_difficulty_level(diff_score)

        questions.append({
            "id": int(qid),
            "metadata": {
                "difficulty": diff_level,          # <-- numeric: 1 easy, 2 medium, 3 hard
                "difficulty_score": round(diff_score, 3),  # optional extra
                "masechet": masechet,
                "daf": daf
            },
            "question": qtext,
            "options": options,                 # shuffled list
            "options_map": options_map,         # {"א": "...", "ב": "...", "ג": "...", "ד": "..."}
            "correct_index": correct_index,     # 0..3 after shuffle
            "correct_letter": correct_letter,   # "א".."ד"
            "correct_answer": correct_answer,   # text
            "prompt": prompt
        })

    return questions

# ---------------------------
# Batch over a folder and write JSONL
# ---------------------------

def process_all_html(input_dir='HTML files', output_file='questions.jsonl', seed=None):
    """
    Walk the directory, parse all .html files, and write them as JSONL.
    Set `seed` for deterministic shuffling (recommended for reproducible datasets).
    """
    rng = random.Random(seed) if seed is not None else random

    all_data = []
    files = sorted(os.listdir(input_dir))
    for file in files:
        if file.lower().endswith('.html'):
            path = os.path.join(input_dir, file)
            print(f"📄 Processing {file}...")
            qs = extract_from_html_file(path, rng=rng)
            all_data.extend(qs)

    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in all_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f"✅ Finished! {len(all_data)} questions saved to {output_file}")

# ---------------------------
# CLI
# ---------------------------

def compute_statistics(jsonl_file='questions.jsonl', output_txt='stats.txt'):
    """
    Reads the generated JSONL and outputs:
    - Number of questions per masechet
    - Inside each masechet: number of questions by difficulty
    - Total number of unique masechtot
    Saves the report to a text file as well.
    """
    stats = defaultdict(lambda: defaultdict(int))

    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            q = json.loads(line)
            masechet = q.get("metadata", {}).get("masechet") or "Unknown"
            difficulty = q.get("metadata", {}).get("difficulty")
            stats[masechet][difficulty] += 1

    unique_masechtot_count = len(stats)

    report_lines = ["📊 Statistics:"]
    report_lines.append(f"Total unique masechtot: {unique_masechtot_count}\n")

    for masechet, diff_counts in stats.items():
        total = sum(diff_counts.values())
        report_lines.append(f"{masechet} — total {total} questions")
        for diff, count in sorted(diff_counts.items()):
            label = {1: "Easy", 2: "Medium", 3: "Hard"}.get(diff, diff)
            report_lines.append(f"  {label}: {count}")
        report_lines.append("")  # blank line for readability

    report_text = "\n".join(report_lines)

    # Print to console
    print(report_text)

    # Write to file
    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"\n✅ Statistics saved to {output_txt}")

    return stats

if __name__ == "__main__":
    process_all_html(input_dir='HTML files', output_file='questions.jsonl', seed=42)
    compute_statistics('questions.jsonl', 'stats.txt')
