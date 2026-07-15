import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)


def detect_hand(frame):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    return detector.detect(mp_image)


def crop_hand(frame, results):

    h, w, _ = frame.shape

    if len(results.hand_landmarks) == 0:
        return None

    xs = []
    ys = []

    for p in results.hand_landmarks[0]:

        xs.append(int(p.x * w))
        ys.append(int(p.y * h))

    margin = 40

    x1 = max(min(xs) - margin, 0)
    y1 = max(min(ys) - margin, 0)

    x2 = min(max(xs) + margin, w)
    y2 = min(max(ys) + margin, h)

    hand = frame[y1:y2, x1:x2]

    return hand