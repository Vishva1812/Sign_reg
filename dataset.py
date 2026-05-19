import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# CONFIG
DATA_PATH = "data"
ACTIONS = ["NULL", "HELLO", "THANK YOU", "WHAT", "PERFECT", "YES", "ARE", "NO", "YOU", "PLEASE", "GOODBYE"]  # Add more signs
SEQUENCE_LENGTH = 30
NO_SEQUENCES = 80  # Increase for better performance

POSE_MODEL = "models/pose_landmarker_lite.task"
HAND_MODEL = "models/hand_landmarker.task"

# Create folders
for action in ACTIONS:
    for seq in range(NO_SEQUENCES):
        os.makedirs(os.path.join(DATA_PATH, action, str(seq)), exist_ok=True)

# Initialize Pose Landmarker
pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=POSE_MODEL),
    running_mode=vision.RunningMode.VIDEO
)
pose_landmarker = vision.PoseLandmarker.create_from_options(pose_options)

# Initialize Hand Landmarker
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
    reference = keypoints[0]  # nose as origin
    keypoints -= reference
    return keypoints.flatten()

def extract_keypoints(pose_result, hand_result):
    # Pose landmarks
    pose = np.zeros((33, 3))
    if pose_result.pose_landmarks:
        for i, lm in enumerate(pose_result.pose_landmarks[0]):
            pose[i] = [lm.x, lm.y, lm.z]

    # Hand landmarks
    hands = np.zeros((42, 3))  # 21 per hand
    if hand_result.hand_landmarks:
        for hand_idx, hand in enumerate(hand_result.hand_landmarks):
            for i, lm in enumerate(hand):
                hands[hand_idx * 21 + i] = [lm.x, lm.y, lm.z]

    keypoints = np.concatenate([pose, hands])
    return normalize_keypoints(keypoints)

# Main loop
for action in ACTIONS:
    for seq in range(NO_SEQUENCES):
        sequence = []
        print(f"Collecting {action} Sequence {seq}")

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

            cv2.putText(frame, f"{action} Seq {seq}",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)
            cv2.imshow("Collecting Data", frame)
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

        # Save sequence
        for frame_num, kp in enumerate(sequence):
            np.save(os.path.join(DATA_PATH, action, str(seq), f"{frame_num}.npy"), kp)

cap.release()
cv2.destroyAllWindows()
