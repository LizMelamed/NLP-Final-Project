import os
import re
import json
import html
import random

HEBREW_LETTERS = ['א', 'ב', 'ג', 'ד']
LETTER_TO_INDEX = {l: i for i, l in enumerate(HEBREW_LETTERS)}

# ---------------------------
# Text normalization helpers
# ---------------------------

def normalize_hebrew(text: str) -> str:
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


def strip_letter_prefix(raw: str) -> str:
    """Remove א./ב./ג./ד. style prefixes from answer text."""
    m = re.match(r'^[א-ד]\s*[\.\-)\]]\s*(.*)$', (raw or "").strip())
    return m.group(1).strip() if m else (raw or "").strip()

def build_prompt(question_text: str, options_map: dict) -> str:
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
# Metadata extraction
# ---------------------------

# Keep EXACT canonical names if they appear anywhere in the title
CANON_MASECHET = ["בא-קמא", "סוכה", "יבמות", "כתובות", "קידושין"]

def clean_masechet(raw: str):
    """
    Return a canonical masechet if it appears in 'raw'.
    Otherwise return the trimmed raw (still normalized outside) or None.
    """
    if not raw:
        return None
    txt = raw.strip()
    # If any canonical token appears anywhere, return exactly that token
    for token in CANON_MASECHET:
        if token in txt:
            return token

    # Otherwise, try to strip common trailing words like 'פרק ...'
    # e.g., 'מכות פרק שני' -> 'מכות'
    txt = re.sub(r'\s+פרק\b.*$', '', txt).strip()
    # And remove stray commas at the end
    txt = txt.strip(' ,')
    return txt or None


def _extract_topic_fields(content: str):
    """
    Try to read masechet + daf from either lblTitle or bcTitle.
    - Prefer full 'מסכת <masechet> דף <daf>'
    - If no 'דף', still return 'masechet' using a fallback
    - Then force canonical names if any of:
        בא-קמא, סוכה, יבמות, כתובות, קידושין
    """
    def parse_topic(txt):
        t = normalize_hebrew(txt or "")

        # Only keep the part before the author after a slash (e.g., '... / הראל שפירא')
        t = t.split('/', 1)[0].strip()

        # 1) Full pattern: 'מסכת <masechet> דף <daf>'
        m_full = re.search(r'מסכת\s+(.+?)\s+דף\s+([^\s/]+)', t)
        if m_full:
            m_raw = m_full.group(1).strip()
            daf = m_full.group(2).strip()
            masechet = clean_masechet(m_raw)
            return masechet, daf

        # 2) Fallbacks for "מסכת <masechet> ..." without daf
        #    Example: 'שאלות אמריקאיות על מסכת מכות פרק שני'
        m_only = re.search(r'מסכת\s+(.+)$', t)
        if m_only:
            m_raw = m_only.group(1).strip()
            # stop at דף / פרק / end, or punctuation that usually separates the rest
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


def _extract_difficulty(content: str):
    """Try to extract difficulty if present. Returns string or None."""
    m = re.search(r'id="ContentPlaceHolderMain_lblLevel"[^>]*>(.*?)</span>', content, re.DOTALL)
    if m:
        return normalize_hebrew(m.group(1))
    m = re.search(r'class="difficulty"[^>]*>(.*?)</', content, re.DOTALL)
    if m:
        return normalize_hebrew(m.group(1))
    m = re.search(r'רמת\s+קושי[:\s]*</?[^>]*>\s*([^<]+)<', content, re.DOTALL)
    if m:
        return normalize_hebrew(m.group(1))
    return None

# Optional: sometimes pages include a visible "תשובה 1/א" span — we can cross-check
def _extract_correct_from_span(content: str):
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
# Core extractor (VERIFIES correct by ID, then shuffles)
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
    difficulty = _extract_difficulty(content)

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
            is_correct = (aid == correct_id)  # VERIFY by matching Answer's ID to Question's correct_id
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

        # (Optional) cross-check with visible span if exists (original order vs ID)
        span_idx = _extract_correct_from_span(content)
        if debug and span_idx is not None:
            orig_ids = [int(aid) for (aid, _txt) in raw_answers]
            try:
                orig_idx_by_id = orig_ids.index(correct_id) if correct_id is not None else None
            except ValueError:
                orig_idx_by_id = None
            if orig_idx_by_id is not None and orig_idx_by_id != span_idx:
                print(f"[WARN] qid={qid}: span-correct={span_idx} disagrees with correct_id position={orig_idx_by_id}")

        # Build the prompt with clean letter prefixes
        prompt = build_prompt(qtext, options_map)

        questions.append({
            "id": int(qid),
            "prompt": prompt
        })

    return questions

# ---------------------------
# Batch over a folder and write JSONL
# ---------------------------

def process_all_html(input_dir='HTML files', output_file='questions_prompt.jsonl', seed=None):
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

if __name__ == "__main__":
    # Fix the seed for reproducible option shuffling; change/remove to reshuffle differently.
    process_all_html(input_dir='HTML files', output_file='questions.jsonl', seed=42)
