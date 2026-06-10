import re
import subprocess
import sys

nlp = None

def get_nlp():
    global nlp
    if nlp is not None:
        return nlp
    
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("SpaCy model 'en_core_web_sm' not found. Downloading programmatically...")
        try:
            subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
            nlp = spacy.load("en_core_web_sm")
            print("SpaCy model 'en_core_web_sm' downloaded and loaded successfully.")
        except Exception as e:
            print(f"Error downloading/loading SpaCy model: {e}")
            raise e
    return nlp

IMPORTANCE_KEYWORDS = {
    "exam", "deadline", "urgent", "important", "project",
    "meeting", "submit", "assignment", "test", "due", "quiz",
    "sanskrit", "civilization", "harappa", "vedic", "artifact",
    "dynasty", "museum", "ruins", "excavation", "inscription",
    "seal", "steatite", "ashoka", "gupta", "chola", "dharma",
    "cuneiform", "hieroglyph", "mummification", "pharaoh", "dinar",
    "veena", "monsoon", "buddhism"
}

def extract_concepts(text: str) -> list[dict]:
    """
    Extract key concepts from user input.
    Returns a list of concept dicts with keyword_flag set.
    """
    nlp_model = get_nlp()
    doc = nlp_model(text.lower())
    concepts = []

    seen = set()
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue
        lemma = token.lemma_.strip()
        if len(lemma) < 3 or lemma in seen:
            continue
        seen.add(lemma)
        concepts.append({
            "concept": lemma,
            "keyword_flag": 1 if lemma in IMPORTANCE_KEYWORDS else 0
        })

    # Also pick named entities
    for ent in doc.ents:
        lemma = ent.text.lower().strip()
        if lemma not in seen and len(lemma) >= 2:
            seen.add(lemma)
            concepts.append({
                "concept": lemma,
                "keyword_flag": 1 if lemma in IMPORTANCE_KEYWORDS else 0
            })

    return concepts