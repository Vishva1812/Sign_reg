import torch
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from model import STGCN_LSTM
import voice as voc

ACTIONS = np.array(["NULL","HELLO","THANK YOU","WHAT", "PERFECT", "YES", "ARE", "NO", "YOU", "PLEASE", "GOODBYE"])
SEQUENCE_LENGTH = 30
NUM_JOINTS = 75
POSE_MODEL = "models/pose_landmarker_lite.task"
HAND_MODEL = "models/hand_landmarker.task"
sentence = ""

model = STGCN_LSTM(len(ACTIONS), NUM_JOINTS)
model.load_state_dict(torch.load("sign_model.pth"))
model.eval()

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
sequence = []
timestamp = 0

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

while cap.isOpened():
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
    sequence = sequence[-SEQUENCE_LENGTH:]

    if len(sequence) == SEQUENCE_LENGTH:

        seq_np = np.array(sequence).reshape(SEQUENCE_LENGTH, NUM_JOINTS, 3) 
        input_data = torch.tensor(seq_np, dtype=torch.float32)
        input_data = input_data.permute(2, 0, 1).unsqueeze(0)  
        
        print("input_data.shape:", input_data.shape)

        with torch.no_grad():
            res = model(input_data)
            probs = torch.softmax(res, dim=1)
            confidence = torch.max(probs)

            if confidence > 0.8:
                pred = ACTIONS[torch.argmax(probs)]
            else:
                pred = "..."

    else:
        pred = "..."

    cv2.putText(frame, pred, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    cv2.imshow("Live Sign Recognition", frame)
    key = cv2.waitKey(10) & 0xFF

    if key == 13: # Press enter key to build a sentence with recognized words
        sentence = sentence + " " + str(pred)
        print("Added:", pred)

    elif key == 27: # Press ESC key to clear the contents
        sentence = ""
        print("Sentence cleared")
 
    elif key == ord('t'): # Press key 't' to speak
        sentence = str(sentence).replace('NULL',"")
        sentence = sentence.replace("...","")
        print(f'The sentence is {sentence}')
        voc.speak_text(sentence, 'tamil')
        sentence = ""

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()