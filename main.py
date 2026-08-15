import cv2
import mediapipe as mp
import math



from pycaw.pycaw import (
    AudioUtilities,
    IAudioEndpointVolume
)

# ---------------- AUDIO SETUP ---------------- #
interface = AudioUtilities.GetSpeakers()
volume = interface.EndpointVolume

# ---------------- CAMERA SETUP ---------------- #
camera = cv2.VideoCapture(0)

# ---------------- HAND SETUP ---------------- #
mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

while True:

    # Read frame
    success, frame = camera.read()

    # Convert BGR to RGB
    rgbFrame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Detect hands
    results = hands.process(rgbFrame)

    # Landmark list
    lmList = []

    # If hands detected
    if results.multi_hand_landmarks:

        for handLandmarks in results.multi_hand_landmarks:

            for id, lm in enumerate(
                    handLandmarks.landmark):

                h, w, c = frame.shape

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                lmList.append((id, cx, cy))

            # Draw hand
            mpDraw.draw_landmarks(
                frame,
                handLandmarks,
                mpHands.HAND_CONNECTIONS
            )

    # If landmarks exist
    if len(lmList) != 0:

        # Thumb tip
        x1, y1 = lmList[4][1], lmList[4][2]

        # Index finger tip
        x2, y2 = lmList[8][1], lmList[8][2]

        # Draw circles
        cv2.circle(
            frame,
            (x1, y1),
            15,
            (255, 0, 255),
            cv2.FILLED
        )

        cv2.circle(
            frame,
            (x2, y2),
            15,
            (255, 0, 255),
            cv2.FILLED
        )

        # Draw line
        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            (255, 0, 255),
            3
        )

        # Center point
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        cv2.circle(
            frame,
            (cx, cy),
            15,
            (0, 255, 0),
            cv2.FILLED
        )

        # Calculate distance
        length = math.hypot(
            x2 - x1,
            y2 - y1
        )

        # Volume control

        vol = length / 200

# Keep volume between 0 and 1
        if vol > 1:
            vol = 1

        if vol < 0:
            vol = 0

        # Set system volume
        volume.SetMasterVolumeLevelScalar(
            vol,
            None
        )

        # Show distance
        cv2.putText(
            frame,
            str(int(length)),
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

    # Show webcam
    cv2.imshow(
        "AI Gesture Volume Control",
        frame
    )

    # ESC to exit
    if cv2.waitKey(1) == 27:
        break

camera.release()
cv2.destroyAllWindows()