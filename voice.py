from gtts import gTTS
from deep_translator import GoogleTranslator
import os
import time
import tempfile

try:
    from playsound import playsound
    _USE_PLAYSOUND = True
except ImportError:
    _USE_PLAYSOUND = False

try:
    import pygame
    _USE_PYGAME = True
except ImportError:
    _USE_PYGAME = False


def speak_text(text, language="english"):
    """
    Translate `text` into `language`, speak it aloud, and return the translated text.
    Supports: english, hindi, tamil
    Uses a curated sign-word dictionary to avoid Google Translate transliterations.
    """
    lang_map = {
        "english": "en",
        "hindi":   "hi",
        "tamil":   "ta"
    }

    if language.lower() not in lang_map:
        raise ValueError("Language must be: english, hindi, or tamil")

    lang_code = lang_map[language.lower()]

    # ── Curated translations for all known sign classes ───────────────────────
    _DICT = {
        "tamil": {
            "HELLO": "வணக்கம்", "THANKYOU": "நன்றி", "WHAT": "என்ன",
            "PERFECT": "அருமை", "YES": "ஆம்", "ARE": "இருக்கிறீர்கள்",
            "NO": "இல்லை", "YOU": "நீங்கள்", "PLEASE": "தயவுசெய்து",
            "GOODBYE": "விடைபெறுகிறேன்", "HOW": "எப்படி",
            "DRINK": "குடிக்க", "EAT": "சாப்பிட", "WHERE": "எங்கே",
        },
        "hindi": {
            "HELLO": "नमस्ते", "THANKYOU": "धन्यवाद", "WHAT": "क्या",
            "PERFECT": "बिल्कुल सही", "YES": "हाँ", "ARE": "हैं",
            "NO": "नहीं", "YOU": "आप", "PLEASE": "कृपया",
            "GOODBYE": "अलविदा", "HOW": "कैसे",
            "DRINK": "पीना", "EAT": "खाना", "WHERE": "कहाँ",
        },
    }

    # ── Translate if not English ──────────────────────────────────────────────
    if lang_code != "en":
        word_dict = _DICT.get(language.lower(), {})
        translated_words = []
        for word in text.split():
            if word.upper() in word_dict:
                translated_words.append(word_dict[word.upper()])
            else:
                try:
                    translated_words.append(
                        GoogleTranslator(source='auto', target=lang_code).translate(word)
                    )
                except Exception:
                    translated_words.append(word)
        text_to_speak = " ".join(translated_words)
    else:
        text_to_speak = text

    print(f"Speaking ({language}): {text_to_speak}")

    # ── Save TTS to a unique temp file ────────────────────────────────────────
    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp_path = tmp.name
    tmp.close()

    try:
        tts = gTTS(text=text_to_speak, lang=lang_code)
        tts.save(tmp_path)

        # ── Play audio ────────────────────────────────────────────────────────
        if _USE_PLAYSOUND:
            playsound(tmp_path)
        elif _USE_PYGAME:
            pygame.mixer.init()
            pygame.mixer.music.load(tmp_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            pygame.mixer.quit()
        else:
            # Fallback: use Windows built-in via PowerShell
            os.system(
                f'powershell -c "(New-Object Media.SoundPlayer \'{tmp_path}\').PlaySync()"'
            )
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

    # Return the translated text so callers can display it
    return text_to_speak


if __name__ == "__main__":
    speak_text("Welcome to the voice conversion system", "hindi")
    speak_text("Welcome to the voice conversion system", "tamil")
    speak_text("Welcome to the voice conversion system", "english")