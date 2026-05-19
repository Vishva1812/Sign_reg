import os

# Path to ISL images folder
BASE_PATH = "isl_signs"
WORD_PATH = os.path.join(BASE_PATH, "words")

# Build a lookup map once at import: normalised_key → actual filename
# Handles any mix of case, spaces, underscores in filenames.
_IMAGE_MAP: dict[str, str] = {}

def _build_map():
    global _IMAGE_MAP
    _IMAGE_MAP = {}
    if not os.path.isdir(WORD_PATH):
        return
    for fname in os.listdir(WORD_PATH):
        stem, ext = os.path.splitext(fname)
        if ext.lower() in (".jpg", ".jpeg", ".png"):
            key = _normalise(stem)
            _IMAGE_MAP[key] = fname


def _normalise(text: str) -> str:
    """Lowercase and strip all spaces & underscores for fuzzy matching."""
    return text.lower().replace(" ", "").replace("_", "")


_build_map()   # run after _normalise is defined


def _make_entry(phrase: str, fname: str | None) -> dict:
    slug = phrase.lower().replace(" ", "_")
    return {
        "word":      phrase.upper(),
        "image_url": f"/sign-image/{slug}" if fname else None,
        "found":     fname is not None,
        "filename":  fname or ""
    }


def get_sign_images(sentence: str) -> list[dict]:
    """
    Greedy left-to-right matching:
    First try to match a 2-word phrase (e.g. 'thank you', 'good bye'),
    then fall back to a single word.

    Returns: [{word, image_url, found}, ...]
    No cv2 / separate window — browser handles display.
    """
    words   = sentence.strip().split()
    results = []
    i = 0

    while i < len(words):
        # Try 2-word phrase first
        if i + 1 < len(words):
            phrase2 = words[i] + " " + words[i + 1]
            key2    = _normalise(phrase2)
            if key2 in _IMAGE_MAP:
                results.append(_make_entry(phrase2, _IMAGE_MAP[key2]))
                i += 2
                continue

        # Single word
        key1  = _normalise(words[i])
        fname = _IMAGE_MAP.get(key1)
        results.append(_make_entry(words[i], fname))
        i += 1

    return results


def sentence_to_isl(sentence: str) -> list[dict]:
    """Alias kept for backward compatibility."""
    return get_sign_images(sentence)
