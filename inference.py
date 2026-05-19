import torch
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from model import STGCN_LSTM
import threading
import voice as voc

# ── Config ──────────────────────────────────────────────────────────────────
ACTIONS = np.array([
    "NULL", "HELLO", "THANKYOU", "WHAT", "PERFECT",
    "YES",  "ARE", "NO", "YOU",  "PLEASE", "GOODBYE",
    # ---- NEW WORDS ----
    "HOW", "DRINK", "EAT", "WHERE"
])
SEQUENCE_LENGTH = 30
NUM_JOINTS = 75
POSE_MODEL = "models/pose_landmarker_lite.task"
HAND_MODEL = "models/hand_landmarker.task"

# ── Shared state (thread-safe via lock) ─────────────────────────────────────
_lock = threading.Lock()
_current_frame: bytes | None = None   # JPEG bytes for MJPEG stream
_current_pred: str = "..."
_current_sentence: str = ""
_translated_sentence: str = ""        # Last spoken text after translation
_running: bool = False
_cap = None
_thread = None

# ── Model ────────────────────────────────────────────────────────────────────
model = None
try:
    ckpt = torch.load("sign_model.pth", map_location="cpu", weights_only=False)
    # Checkpoint is saved as {"epoch":…, "model": state_dict, "actions":…, "val_acc":…}
    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
        if "actions" in ckpt:
            ACTIONS = np.array(ckpt["actions"])   # sync class list from checkpoint
    else:
        state_dict = ckpt                          # plain state_dict (older saves)

    model = STGCN_LSTM(len(ACTIONS), NUM_JOINTS)  # build with correct num_classes
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[inference] Model loaded OK — {len(ACTIONS)} classes.")
except Exception as e:
    print(f"[inference] WARNING: Could not load model weights: {e}")
    print("[inference] Running without pre-trained weights. Predictions will be skipped.")


# ── MediaPipe (lazy — created in start()) ────────────────────────────────────
pose_landmarker = None
hand_landmarker = None


# ── Helpers ──────────────────────────────────────────────────────────────────
def normalize_keypoints(keypoints):
    keypoints = keypoints.reshape(NUM_JOINTS, 3)
    reference = keypoints[0]
    keypoints -= reference
    return keypoints.flatten()


def extract_keypoints(pose_result, hand_result):
    pose = np.zeros((33, 3))
    if pose_result.pose_landmarks:
        for i, lm in enumerate(pose_result.pose_landmarks[0]):
            pose[i] = [lm.x, lm.y, lm.z]

    hands = np.zeros((42, 3))
    if hand_result.hand_landmarks:
        for hand_idx, hand in enumerate(hand_result.hand_landmarks):
            for i, lm in enumerate(hand):
                hands[hand_idx * 21 + i] = [lm.x, lm.y, lm.z]

    keypoints = np.concatenate([pose, hands])
    return normalize_keypoints(keypoints)


def _encode_frame(frame: np.ndarray) -> bytes:
    """Encode a BGR frame to JPEG bytes."""
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes()


# ── Background capture thread ─────────────────────────────────────────────────
def _capture_loop():
    global _current_frame, _current_pred, _current_sentence, _running, _cap

    sequence = []
    timestamp = 0

    while _running:
        ret, frame = _cap.read()
        if not ret:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        pose_result = pose_landmarker.detect_for_video(mp_image, timestamp)
        hand_result = hand_landmarker.detect_for_video(mp_image, timestamp)
        timestamp += 1

        keypoints = extract_keypoints(pose_result, hand_result)
        sequence.append(keypoints)
        sequence = sequence[-SEQUENCE_LENGTH:]

        if len(sequence) == SEQUENCE_LENGTH and model is not None:
            seq_np = np.array(sequence).reshape(SEQUENCE_LENGTH, NUM_JOINTS, 3)
            input_data = torch.tensor(seq_np, dtype=torch.float32)
            input_data = input_data.permute(2, 0, 1).unsqueeze(0)

            with torch.no_grad():
                res = model(input_data)
                probs = torch.softmax(res, dim=1)
                confidence = torch.max(probs)
                pred = ACTIONS[torch.argmax(probs)] if confidence > 0.8 else "..."
        else:
            pred = "..."

        # Overlay on frame
        cv2.putText(frame, f"Prediction: {pred}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        with _lock:
            cv2.putText(frame, f"Sentence: {_current_sentence}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.putText(frame,
                    "Use the controls below to manage the session",
                    (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        jpeg = _encode_frame(frame)
        with _lock:
            _current_frame = jpeg
            _current_pred = pred

    # Release on stop
    if _cap:
        _cap.release()
        _cap = None
    with _lock:
        _current_frame = None


# ── Public API (called by app.py) ─────────────────────────────────────────────
def start():
    """Start the capture thread if not already running."""
    global _running, _cap, _thread, pose_landmarker, hand_landmarker
    if _running:
        return
    # Lazy-init MediaPipe (deferred to save RAM at startup)
    if pose_landmarker is None:
        pose_opts = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=POSE_MODEL),
            running_mode=vision.RunningMode.VIDEO
        )
        pose_landmarker = vision.PoseLandmarker.create_from_options(pose_opts)
    if hand_landmarker is None:
        hand_opts = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=HAND_MODEL),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2
        )
        hand_landmarker = vision.HandLandmarker.create_from_options(hand_opts)
    _cap = cv2.VideoCapture(0)
    _running = True
    _thread = threading.Thread(target=_capture_loop, daemon=True)
    _thread.start()


def stop():
    """Stop the capture thread."""
    global _running
    _running = False


def get_frame() -> bytes | None:
    with _lock:
        return _current_frame


def get_state() -> dict:
    with _lock:
        return {
            "prediction": _current_pred,
            "sentence": _current_sentence,
            "translated_sentence": _translated_sentence,
            "running": _running
        }


def add_word():
    """Append the current prediction to the sentence."""
    global _current_sentence, _current_pred
    with _lock:
        if _current_pred not in ("...", "NULL"):
            _current_sentence = (_current_sentence + " " + _current_pred).strip()
        return _current_sentence


def clear_sentence():
    global _current_sentence, _translated_sentence
    with _lock:
        _current_sentence = ""
        _translated_sentence = ""


def speak(language: str = "english"):
    """Speak the current sentence in the given language via gTTS.
    Returns (original_text, translated_text) tuple.
    """
    global _translated_sentence
    with _lock:
        text = _current_sentence.replace("NULL", "").replace("...", "").strip()
    if not text:
        return "", ""

    # Do translation + TTS synchronously in a side-thread, but wait for
    # the translation result so we can return it immediately to the caller.
    result_holder = [""]

    def _worker():
        translated = voc.speak_text(text, language)
        result_holder[0] = translated
        with _lock:
            # Store so polling can pick it up too
            global _translated_sentence
            _translated_sentence = translated

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    # Wait briefly (up to 8 s) for translation to complete
    t.join(timeout=8)
    translated = result_holder[0] or text
    with _lock:
        _translated_sentence = translated
    return text, translated


def translate(language: str = "english") -> str:
    """Translate the current sentence to the given language without speaking.
    Uses a curated dictionary for all known sign words to ensure accurate
    translations (avoids Google Translate transliterating short/uppercase words).
    Falls back to Google Translate for any unknown words.
    """
    from deep_translator import GoogleTranslator

    # ── Curated translations for every known sign class ──────────────────────
    _DICT = {
        "tamil": {
            "HELLO":    "வணக்கம்",
            "THANKYOU": "நன்றி",
            "WHAT":     "என்ன",
            "PERFECT":  "அருமை",
            "YES":      "ஆம்",
            "ARE":      "இருக்கிறீர்கள்",
            "NO":       "இல்லை",
            "YOU":      "நீங்கள்",
            "PLEASE":   "தயவுசெய்து",
            "GOODBYE":  "விடைபெறுகிறேன்",
            "HOW":      "எப்படி",
            "DRINK":    "குடிக்க",
            "EAT":      "சாப்பிட",
            "WHERE":    "எங்கே",
        },
        "hindi": {
            "HELLO":    "नमस्ते",
            "THANKYOU": "धन्यवाद",
            "WHAT":     "क्या",
            "PERFECT":  "बिल्कुल सही",
            "YES":      "हाँ",
            "ARE":      "हैं",
            "NO":       "नहीं",
            "YOU":      "आप",
            "PLEASE":   "कृपया",
            "GOODBYE":  "अलविदा",
            "HOW":      "कैसे",
            "DRINK":    "पीना",
            "EAT":      "खाना",
            "WHERE":    "कहाँ",
        },
    }

    lang_map = {"english": "en", "hindi": "hi", "tamil": "ta"}
    with _lock:
        text = _current_sentence.replace("NULL", "").replace("...", "").strip()
    if not text:
        return ""
    lang_code = lang_map.get(language.lower(), "en")
    if lang_code == "en":
        return text          # No translation needed for English

    word_dict = _DICT.get(language.lower(), {})
    translated_words = []
    for word in text.split():
        if word.upper() in word_dict:
            translated_words.append(word_dict[word.upper()])
        else:
            # Fallback: ask Google Translate for unknown words
            try:
                translated_words.append(
                    GoogleTranslator(source="auto", target=lang_code).translate(word)
                )
            except Exception:
                translated_words.append(word)

    return " ".join(translated_words)


def is_running() -> bool:
    with _lock:
        return _running