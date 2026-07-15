import cv2
from collections import deque, Counter

from model import predict
from hand_detector import detect_hand, crop_hand

# =====================================
# Webcam
# =====================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Cannot open webcam")

# =====================================
# Globals
# =====================================

latest_prediction = "Waiting..."
latest_confidence = 0.0

prediction_history = deque(maxlen=10)

CONFIDENCE_THRESHOLD = 10

# =====================================
# Webcam Generator
# =====================================

def generate_frames():
    print("generate_frames() started")

    global latest_prediction
    global latest_confidence

    while True:

        success, frame = camera.read()

        if not success:
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        # ----------------------------------
        # Detect Hand
        # ----------------------------------

        results = detect_hand(frame)

        h, w, _ = frame.shape

        if len(results.hand_landmarks) > 0:

            xs = []
            ys = []

            for point in results.hand_landmarks[0]:

                x = int(point.x * w)
                y = int(point.y * h)

                xs.append(x)
                ys.append(y)

                cv2.circle(frame, (x, y), 5, (255, 0, 0), -1)

            margin = 40

            x1 = max(min(xs) - margin, 0)
            y1 = max(min(ys) - margin, 0)

            x2 = min(max(xs) + margin, w)
            y2 = min(max(ys) + margin, h)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # ----------------------------------
        # Crop Hand
        # ----------------------------------

        hand = crop_hand(frame, results)

        print("Hand is None:", hand is None)

        if hand is None:

            prediction_history.clear()

            latest_prediction = "No Hand"
            latest_confidence = 0

        else:

            print("Hand Shape:", hand.shape)

            cv2.imshow("Detected Hand", hand)

            rgb = cv2.cvtColor(hand, cv2.COLOR_BGR2RGB)

            word, confidence = predict(rgb)

            if confidence < CONFIDENCE_THRESHOLD:

                prediction_history.clear()

                latest_prediction = "No Sign Detected"
                latest_confidence = confidence

            else:

                prediction_history.append(word)

                latest_prediction = Counter(
                    prediction_history
                ).most_common(1)[0][0]

                latest_confidence = confidence

        # ----------------------------------
        # Prediction Color
        # ----------------------------------

        if latest_prediction == "No Hand":

            color = (255, 255, 255)

        elif latest_prediction == "No Sign Detected":

            color = (0, 0, 255)

        elif latest_confidence >= 90:

            color = (0, 255, 0)

        elif latest_confidence >= 75:

            color = (0, 255, 255)

        else:

            color = (0, 165, 255)

        # ----------------------------------
        # Prediction Box
        # ----------------------------------

        cv2.rectangle(
            frame,
            (10, 10),
            (650, 80),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            f"{latest_prediction} ({latest_confidence:.2f}%)",
            (20, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        # ----------------------------------
        # Encode
        # ----------------------------------

        ret, buffer = cv2.imencode(".jpg", frame)

        if not ret:
            continue

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame +
            b'\r\n'
        )
    print("Opening webcam...")
camera = cv2.VideoCapture(0)
print("Webcam opened")

if not camera.isOpened():
    raise RuntimeError("Cannot open webcam")

print("Camera initialization finished")