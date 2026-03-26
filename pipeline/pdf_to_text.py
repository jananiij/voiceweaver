# pipeline/pdf_to_text.py
import PyPDF2
import re
import nltk
from nltk.tokenize import sent_tokenize
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def pdf_to_sentences(pdf_path):
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        raw = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                raw += page_text + "\n"
    text = raw.strip()
    text = re.sub(r'[“”]', '"', text)
    text = re.sub(r'[‘’]', "'", text)
    text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    title = None
    if lines and len(lines[0].split()) <= 12 and lines[0][0].isupper() and not lines[0].endswith(('.', '!', '?')):
        title = lines[0]
        text = text.replace(title, "", 1).strip()
    else:
        title = None
    sentences = sent_tokenize(text)
    cleaned = []
    for s in sentences:
        s = s.strip()
        if not s or len(s) < 10:
            continue
        s = re.sub(r'\bquote\.?\b', '', s, flags=re.I)
        s = re.sub(r'"\s*$', '', s)
        s = re.sub(r'"\.$', '.', s)
        if not re.search(r'[.!?]$', s):
            s += "."
        cleaned.append(s)
    if title:
        clean_title = re.sub(r'\s*-\s*\d+$', '', title).strip()
        clean_title = clean_title.rstrip('.') + "."
        cleaned.insert(0, clean_title)
    print("=== EXTRACTED SENTENCES ===")
    for i, s in enumerate(cleaned, 1):
        print(f"{i}. {s}")
    print(f"\nTotal sentences extracted: {len(cleaned)}\n")
    return cleaned