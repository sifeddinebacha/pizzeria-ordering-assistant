import re

# Simple normalization and language detection for pizzeria assistant

def normalize_text(text: str) -> str:
    """Normalize text: lower, strip punctuation."""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', '', text)
    return text

def detect_language(text: str) -> str:
    """Detect if input is 'fr', 'ar', or 'dz'."""
    # Extremely basic heuristic for this specific pizzeria domain
    text = normalize_text(text)

    # Arabic script range
    if re.search(r'[؀-ۿ]', text):
        return "ar"

    # Simple keyword mapping for Darja (Algerian)
    darja_keywords = ["3endkom", "ana", "bghit", "chhal", "tewsel", "yedi", "dyal",
                      "wahda", "wewda", "ghit", "ghdik", "mshalleh", "kifash", "bch",
                      "wesh", "mweysta", "bzzaf", "chweya", "yestina", "bghatna",
                      "men", "bch", "w", "waahda", "chhal", "tefaddal", "b3a", "3an"]
    if any(word in text for word in darja_keywords):
        return "dz"

    return "fr"

def translate_to_canonical(text: str, lang: str) -> str:
    """Map informal/colloquial items to canonical menu items."""
    # Placeholder for actual translation/mapping logic
    # In a real scenario, this would use an LLM or specific mapping dictionary
    return text
