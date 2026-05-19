import speech_recognition as sr
from deep_translator import GoogleTranslator
import sentence_signs as sen_sign
import time
import sys
sys.stdout.reconfigure(encoding='utf-8')

recognizer = sr.Recognizer()

def capture_and_translate() -> dict:
    """
    Listen on the microphone, recognise speech (Tamil → Hindi → English fallback),
    translate to English, and return a result dict for the Flask API:
    {
        "status":      "success" | "error" | "unclear",
        "recognized":  original text heard,
        "translated":  English translation,
        "signs":       [{word, image_url, found}, ...]
    }
    """
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=8)
    except Exception as e:
        return {"status": "error", "message": str(e), "recognized": "", "translated": "", "signs": []}

    try:
        # Try Tamil first, then Hindi, then English
        recognized = None
        detected_lang = "English"
        for lang_code, lang_name in [("ta-IN", "Tamil"), ("hi-IN", "Hindi"), ("en-US", "English")]:
            try:
                recognized = recognizer.recognize_google(audio, language=lang_code)
                detected_lang = lang_name
                break
            except sr.UnknownValueError:
                continue

        if recognized is None:
            return {"status": "unclear", "recognized": "", "translated": "", "signs": []}

        print(f"Recognized ({detected_lang}): {recognized}")

        # Translate to English
        translated = GoogleTranslator(source='auto', target='en').translate(recognized)
        print(f"Translated (English): {translated}")

        # Get sign images for each word
        signs = sen_sign.get_sign_images(translated)

        return {
            "status":     "success",
            "recognized": recognized,
            "language":   detected_lang,
            "translated": translated,
            "signs":      signs
        }

    except sr.RequestError as e:
        return {"status": "error", "message": str(e), "recognized": "", "translated": "", "signs": []}


if __name__ == "__main__":
    result = capture_and_translate()
    print(result)