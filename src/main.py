import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# For smoothing the cursor movement
prev_x, prev_y = 0, 0
alpha = 0.4  # Smoothing factor

# To prevent multiple clicks for a single gesture
click_debounce_time = 1  # seconds
last_click_time = 0

def is_fist(hand_landmarks, mp_hands):
    """A simple heuristic to check for a fist gesture."""
    try:
        thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
        index_finger_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
        # If the thumb tip is below the index finger's PIP joint,
        # it's likely a fist.
        return thumb_tip.y > index_finger_pip.y
    except Exception:
        return False

def main():
    global prev_x, prev_y, last_click_time

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    screen_width, screen_height = pyautogui.size()

    # Initialize MediaPipe Face Mesh and Hands
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5
    )

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5
    )

    mp_drawing = mp.solutions.drawing_utils

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            continue

        # Flip the image horizontally for a selfie-view display
        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process for face and hand landmarks
        face_results = face_mesh.process(image_rgb)
        hand_results = hands.process(image_rgb)

        # Eye Tracking for Mouse Movement
        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                # Using right eye landmarks for gaze estimation
                # Landmark 473 is the center of the iris
                iris_center = face_landmarks.landmark[473]

                # Using eye corners to estimate movement range
                left_corner = face_landmarks.landmark[33]  # Left corner of the right eye
                right_corner = face_landmarks.landmark[133] # Right corner of the right eye

                # Simple mapping of iris position to screen coordinates
                # We invert the x-axis because the camera is a mirror image
                relative_x = (iris_center.x - right_corner.x) / (left_corner.x - right_corner.x)

                # A simple vertical estimation (less accurate)
                top_lid = face_landmarks.landmark[159]
                bottom_lid = face_landmarks.landmark[145]
                relative_y = (iris_center.y - top_lid.y) / (bottom_lid.y - top_lid.y)


                # Map to screen coordinates
                target_x = screen_width * (1 - relative_x)
                target_y = screen_height * relative_y

                # Apply exponential moving average for smoothing
                smooth_x = alpha * target_x + (1 - alpha) * prev_x
                smooth_y = alpha * target_y + (1 - alpha) * prev_y

                pyautogui.moveTo(smooth_x, smooth_y)
                prev_x, prev_y = smooth_x, smooth_y

                mp_drawing.draw_landmarks(
                    image, face_landmarks, mp_face_mesh.FACEMESH_RIGHT_EYE,
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1)
                )

        # Hand Gesture for Clicking
        if hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                if is_fist(hand_landmarks, mp_hands):
                    current_time = time.time()
                    if current_time - last_click_time > click_debounce_time:
                        pyautogui.click()
                        print("Click!")
                        last_click_time = current_time
                        cv2.putText(image, "CLICK", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)


        cv2.imshow('Mouseless Navigator', image)
        if cv2.waitKey(5) & 0xFF == 27:  # Press 'ESC' to exit
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    hands.close()

if __name__ == '__main__':
    main()
