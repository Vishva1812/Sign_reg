import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

# ── CONFIG — Change WORD to collect each new sign one at a time ────────────────
# New words to collect (one at a time):
#   Step 1 → WORD = "HOW"
#   Step 2 → WORD = "DRINK"
#   Step 3 → WORD = "EAT"
#   Step 4 → WORD = "WHERE"
WORD        = "CALL ME"       # ⬅️  CHANGE THIS for each word
DATA_PATH   = "data"
SEQUENCE_LENGTH = 30
NO_SEQUENCES    = 80
POSE_MODEL  = "models/pose_landmarker_lite.task"
HAND_MODEL  = "models/hand_landmarker.task"
# ───────────────────────────────────────────────────────────────────────────

ACTIONS = [WORD]

# Create folders
for action in ACTIONS:
    for seq in range(NO_SEQUENCES):
        os.makedirs(os.path.join(DATA_PATH, action, str(seq)), exist_ok=True)

# Initialize MediaPipe
pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=POSE_MODEL),
    running_mode=vision.RunningMode.VIDEO
)
pose_landmarker = vision.PoseLandmarker.create_from_options(pose_options)

hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=HAND_MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)
hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)

cap = cv2.VideoCapture(0)
timestamp = 0

def normalize_keypoints(keypoints):
    keypoints = keypoints.reshape(75, 3)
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

print("=" * 50)
print(f"  Collecting data for: {WORD}")
print(f"  {NO_SEQUENCES} sequences x {SEQUENCE_LENGTH} frames each")
print("  Press Q to quit early")
print("=" * 50)

# 3-second countdown
for i in range(3, 0, -1):
    ret, frame = cap.read()
    if ret:
        cv2.putText(frame, f"Starting in {i}...", (100, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 3)
        cv2.putText(frame, f"Get ready to sign {WORD}", (60, 280),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow(f"Collecting {WORD} Data", frame)
        cv2.waitKey(1000)

# Main capture loop
for action in ACTIONS:
    for seq in range(NO_SEQUENCES):
        sequence = []
        print(f"  Collecting {action}  Sequence {seq+1}/{NO_SEQUENCES}")

        # Brief pause between sequences
        ret, frame = cap.read()
        if ret:
            cv2.putText(frame, f"{WORD}  Seq {seq+1}/{NO_SEQUENCES}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Get ready...", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
            cv2.imshow(f"Collecting {WORD} Data", frame)
            cv2.waitKey(500)

        while len(sequence) < SEQUENCE_LENGTH:
            ret, frame = cap.read()
            if not ret:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            pose_result = pose_landmarker.detect_for_video(mp_image, timestamp)
            hand_result = hand_landmarker.detect_for_video(mp_image, timestamp)
            timestamp += 1

            keypoints = extract_keypoints(pose_result, hand_result)
            sequence.append(keypoints)

            # Progress bar
            progress = int((len(sequence) / SEQUENCE_LENGTH) * 200)
            cv2.rectangle(frame, (10, frame.shape[0]-30),
                          (10 + progress, frame.shape[0]-10), (0, 255, 0), -1)
            cv2.rectangle(frame, (10, frame.shape[0]-30),
                          (210, frame.shape[0]-10), (255, 255, 255), 2)

            cv2.putText(frame, f"{WORD}  Seq {seq+1}/{NO_SEQUENCES}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Frame {len(sequence)}/{SEQUENCE_LENGTH}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow(f"Collecting {WORD} Data", frame)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                print("Quit early.")
                cap.release()
                cv2.destroyAllWindows()
                exit()

        # Save sequence
        for frame_num, kp in enumerate(sequence):
            np.save(os.path.join(DATA_PATH, action, str(seq), f"{frame_num}.npy"), kp)

cap.release()
cv2.destroyAllWindows()
print(f"\n✅ {WORD} data collection complete!")

# Remind the user what to collect next
NEW_WORDS = ["HOW", "DRINK", "EAT", "WHERE"]
if WORD in NEW_WORDS:
    idx = NEW_WORDS.index(WORD)
    if idx + 1 < len(NEW_WORDS):
        next_word = NEW_WORDS[idx + 1]
        print(f"\n➡️  Next: open collect_what.py, change WORD = \"{next_word}\" and run again.")
    else:
        print("\n🎉 All 4 new words collected! Now run:")
        print("   .venv\\Scripts\\python.exe train.py")
else:
    print("Now run:  .venv\\Scripts\\python.exe train.py")
