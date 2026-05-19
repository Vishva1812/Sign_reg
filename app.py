# app.py

from flask import Flask, jsonify, render_template, Response, stream_with_context, request, send_file
import subprocess
import os
import time
import inference as inf   # our new streaming inference module
import sign_audio

app = Flask(__name__)


# ── Pages ─────────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template("home.html")


@app.route('/dashboard')
def dashboard():
    return render_template("index.html")


# ── Sign-Recognition (integrated, no separate window) ─────────────────────────
@app.route('/api/start-recognition', methods=['POST'])
def start_recognition():
    inf.start()
    return jsonify({"status": "success", "message": "Recognition started"})


@app.route('/api/stop-recognition', methods=['POST'])
def stop_recognition():
    inf.stop()
    return jsonify({"status": "success", "message": "Recognition stopped"})


def _mjpeg_generator():
    """Yield MJPEG frames for the browser <img> tag."""
    while True:
        frame = inf.get_frame()
        if frame is None:
            # Camera not ready yet – send a 1-second blank
            time.sleep(0.05)
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )
        time.sleep(0.03)   # ~30 fps cap


@app.route('/api/video-feed')
def video_feed():
    return Response(
        stream_with_context(_mjpeg_generator()),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/recognition-state')
def recognition_state():
    """Polling endpoint – returns current prediction, sentence, running flag."""
    return jsonify(inf.get_state())


@app.route('/api/add-word', methods=['POST'])
def add_word():
    sentence = inf.add_word()
    return jsonify({"sentence": sentence})


@app.route('/api/clear-sentence', methods=['POST'])
def clear_sentence():
    inf.clear_sentence()
    return jsonify({"sentence": ""})


@app.route('/api/translate', methods=['POST'])
def translate_sentence():
    """Translate the current sentence to the given language — no TTS, just text."""
    data = request.get_json(silent=True) or {}
    language = data.get('language', 'english').lower()
    translated = inf.translate(language)
    return jsonify({"translated": translated, "language": language})


@app.route('/api/speak', methods=['POST'])
def speak():
    data = request.get_json(silent=True) or {}
    language = data.get('language', 'english').lower()
    original, translated = inf.speak(language)
    if original:
        return jsonify({
            "status": "speaking",
            "original": original,
            "translated": translated,
            "language": language
        })
    return jsonify({"status": "empty", "original": "", "translated": ""}), 200


# ── Voice-to-Sign ─────────────────────────────────────────────────────────────
@app.route('/api/voice-sign', methods=['POST'])
def voice_recognition():
    """Listen on the mic and return recognised text + sign image URLs."""
    try:
        result = sign_audio.capture_and_translate()
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/text-sign', methods=['POST'])
def text_sign():
    """Accept typed text and return sign image URLs (same shape as voice-sign)."""
    import sentence_signs as sen_sign
    data = request.get_json(silent=True) or {}
    text = data.get('text', '').strip()
    if not text:
        return jsonify({"status": "error", "message": "No text provided."}), 400
    try:
        signs = sen_sign.get_sign_images(text)
        return jsonify({
            "status":     "success",
            "recognized": text,
            "language":   "Text",
            "translated": text,
            "signs":      signs
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/sign-image/<word>')
def sign_image(word):
    """Serve a sign-language image for the given word (case-insensitive lookup)."""
    import sentence_signs as ss
    key = ss._normalise(word)
    fname = ss._IMAGE_MAP.get(key)
    if fname:
        path = os.path.join('isl_signs', 'words', fname)
        ext  = os.path.splitext(fname)[1].lower().lstrip('.')
        mime = 'image/jpeg' if ext in ('jpg', 'jpeg') else f'image/{ext}'
        return send_file(path, mimetype=mime)
    return jsonify({"error": "not found"}), 404


@app.route('/api/translate-text', methods=['POST'])
def translate_text():
    """Translate arbitrary text to the given language — no TTS, just text."""
    from deep_translator import GoogleTranslator
    data     = request.get_json(silent=True) or {}
    text     = data.get('text', '').strip()
    language = data.get('language', 'english').lower()
    if not text:
        return jsonify({"translated": ""}), 200
    lang_map = {'english': 'en', 'hindi': 'hi', 'tamil': 'ta'}
    target   = lang_map.get(language, 'en')
    try:
        translated = GoogleTranslator(source='auto', target=target).translate(text)
        return jsonify({"translated": translated, "language": language})
    except Exception as e:
        return jsonify({"translated": text, "error": str(e)}), 200


@app.route('/api/speak-text', methods=['POST'])
def speak_text():
    """Translate arbitrary text and speak it via TTS."""
    from deep_translator import GoogleTranslator
    import pyttsx3, threading
    data     = request.get_json(silent=True) or {}
    text     = data.get('text', '').strip()
    language = data.get('language', 'english').lower()
    if not text:
        return jsonify({"status": "empty"}), 200
    lang_map = {'english': 'en', 'hindi': 'hi', 'tamil': 'ta'}
    target   = lang_map.get(language, 'en')
    try:
        translated = GoogleTranslator(source='auto', target=target).translate(text)
    except Exception:
        translated = text

    def _speak(t):
        engine = pyttsx3.init()
        engine.say(t)
        engine.runAndWait()

    threading.Thread(target=_speak, args=(translated,), daemon=True).start()
    return jsonify({"status": "speaking", "translated": translated}), 200


# ── Data Capture ──────────────────────────────────────────────────────────────

def _run_detached(script_name):
    try:
        if os.name == 'nt':
            DETACHED_PROCESS = 0x00000008
            subprocess.Popen(['python', script_name],
                             creationflags=DETACHED_PROCESS)
        return {"status": "success", "message": f"{script_name} started"}, 200
    except Exception as e:
        return {"status": "error", "message": str(e)}, 500


@app.route('/api/data-capture', methods=['POST'])
def data_recognition():
    resp, code = _run_detached("dataset.py")
    return jsonify(resp), code


if __name__ == '__main__':
    # use_reloader=False prevents Flask from spawning a second process that
    # would try to re-load the large model and run out of memory.
    app.run(debug=True, threaded=True, use_reloader=False)