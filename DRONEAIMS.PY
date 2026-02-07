import cv2
import mediapipe as mp
import math

current_gesture = "NONE"
current_speed = None

def get_current_state():
    return current_gesture, current_speed

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.7
COLOR_TEXT = (0, 255, 255)

TIP_IDS = [4, 8, 12, 16, 20]

def calculate_distance(p1, p2, frame):
    """Calculate pixel distance between two landmarks."""
    h, w, _ = frame.shape

    x1, y1 = int(p1.x * w), int(p1.y * h)
    x2, y2 = int(p2.x * w), int(p2.y * h)

    distance = math.hypot(x2 - x1, y2 - y1)
    return distance, x1, y1, x2, y2


def distance_to_speed(distance):
    """Map finger distance to drone speed."""
    min_dist, max_dist = 20, 200
    min_speed, max_speed = 20, 100

    distance = max(min_dist, min(distance, max_dist))

    speed = ((distance - min_dist) / (max_dist - min_dist)) \
            * (max_speed - min_speed) + min_speed

    return int(speed)


def detect_fingers(landmarks):
    """
    Returns finger state:
    [thumb, index, middle, ring, little]
    1 = open, 0 = closed
    """
    fingers = []

    fingers.append(1 if landmarks[4].x > landmarks[3].x else 0)

    for tip in TIP_IDS[1:]:
        fingers.append(1 if landmarks[tip].y < landmarks[tip - 2].y else 0)

    return fingers


def detect_gesture(fingers):
    """Map finger patterns to drone gestures."""
    if fingers == [0, 1, 0, 0, 0]:
        return "UP"
    elif fingers == [1, 0, 0, 0, 0]:
        return "RIGHT"
    elif fingers == [0, 0, 0, 0, 1]:
        return "LEFT"
    elif fingers == [0, 0, 0, 0, 0]:
        return "LAND"
    elif fingers == [1, 1, 0, 0, 0]:
        return "FORWARD"
    elif fingers == [0, 1, 0, 0, 1]:
        return "FLIP"
    elif fingers == [1, 1, 1, 0, 0]:
        return "BACKWARD"
    elif fingers == [1, 1, 1, 1, 1]:
        return "STOP"
    else:
        return "NONE"

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not accessible")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    current_gesture = "NONE"
    current_speed = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = hand_landmarks.landmark

            thumb_tip = landmarks[4]
            index_tip = landmarks[8]

            distance, x1, y1, x2, y2 = calculate_distance(
                thumb_tip, index_tip, frame
            )

            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)

            fingers = detect_fingers(landmarks)
            current_gesture = detect_gesture(fingers)

            if current_gesture in ["UP", "FORWARD", "BACKWARD"]:
                current_speed = distance_to_speed(distance)

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.putText(
        frame,
        f"Gesture: {current_gesture}",
        (10, 50),
        FONT,
        FONT_SCALE,
        COLOR_TEXT,
        2
    )

    if current_speed is not None:
        cv2.putText(
            frame,
            f"Speed: {current_speed}",
            (10, 90),
            FONT,
            FONT_SCALE,
            (255, 255, 0),
            2
        )

    cv2.imshow("Gesture Controlled Drone", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
