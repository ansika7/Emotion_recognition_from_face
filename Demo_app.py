import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

# -------------------------------
# Load your trained model and label encoder
# -------------------------------
model = load_model("face_landmark_classifier.keras")
label_classes = np.load("label_classes.npy", allow_pickle=True)

# -------------------------------
# Landmark points of interest
# -------------------------------
target_points = [
    # Right Eye
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
    # Left Eye
    263, 249, 390, 373, 374, 380, 381, 382,
    362, 398, 384, 385, 386, 387, 388, 466,
    # Right Eyebrow
    46, 53, 52, 65, 55, 70, 63, 105, 66, 107,
    55, 65, 52, 53, 46,
    # Left Eyebrow
    276, 283, 282, 295, 285, 300, 293, 334, 296, 336,
    285, 295, 282, 283, 276,
    # Outer Lips
    61, 146, 91, 181, 84, 17, 314, 405, 321,
    375, 291, 308, 324, 318, 402, 317, 14,
    87, 178, 88,
    # Inner Lips
    78, 95, 88, 178, 87, 14, 317, 402, 318,
    324, 308, 291, 375, 321, 405, 314, 17,
    84, 181, 91,
    # Upper Lip Line (central ridge)
    185, 40, 39, 37, 0, 267, 269, 270, 409
]

# -------------------------------
# Initialize MediaPipe Holistic
# -------------------------------
mp_holistic = mp.solutions.holistic
holistic_model = mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

capture = cv2.VideoCapture(0)

while capture.isOpened():
    ret, frame = capture.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 600))
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = holistic_model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    cord = []
    index = 0

    if results.face_landmarks is not None:
        for point in results.face_landmarks.landmark:
            if index in target_points:
                x, y, z = point.x, point.y, point.z
                ax, ay = int(x * 800), int(y * 600)
                cv2.circle(image, (ax, ay), 1, (0, 255, 0), -1)
                cord.append([x, y, z])
            index += 1
        
        if len(cord) == 83:
            # Convert to NumPy array and reshape for model input
            cord = np.array(cord).reshape(1, 83, 3)

            # Normalize like training data
            cord = (cord - np.min(cord)) / (np.max(cord) - np.min(cord) + 1e-8)

            # Predict
            pred = model.predict(cord)
            class_index = np.argmax(pred)
            class_label = label_classes[class_index]
            confidence = pred[0][class_index] * 100  # Convert to percentage

            # Display prediction and probability
            text = f"{class_label} ({confidence:.2f}%)"
            cv2.putText(image, text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Facial Landmark Classification", image)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()