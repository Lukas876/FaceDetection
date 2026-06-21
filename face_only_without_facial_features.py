import cv2
import mediapipe as mp
import numpy as np

# ==========================================
# STEUERUNG FÜR DEIN UNI-PROJEKT (BOOLEANS)
# ==========================================
CUT_EYES = True  # Augen ausschneiden (schwarz machen)
CUT_EYEBROWS = True  # Augenbrauen ausschneiden
CUT_MOUTH = True  # Mund ausschneiden
CUT_BEARD_ZONE = False  # Untere Gesichtshälfte (Bart-Zone) ausschneiden

# MediaPipe initialisieren
mp_face_mesh = mp.solutions.face_mesh
cap = cv2.VideoCapture(0)

# 1. Indizes für die verschiedenen Gesichtsmerkmale definieren
# Äußere Gesichtskontur inklusive hochgerechneter Stirn (wie zuvor)
JAW_CONTOUR = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109
]
FOREHEAD_TOP_KI = [10, 338, 297, 332, 284, 251, 54, 103, 67, 109]

# Innere Merkmale
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]

MOUTH = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

# Die Bart-Zone definieren wir über die Wangenknochen nach unten zum Kinn
BEARD_ZONE = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
              356, 389, 251]


# Hilfsfunktion, um Punkte aus den Landmarken in Pixelkoordinaten zu wandeln
def get_pixel_points(face_landmarks, indices, w, h):
    points = []
    for idx in indices:
        landmark = face_landmarks.landmark[idx]
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        points.append([x, y])
    return np.array(points, dtype=np.int32)


with mp_face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5
) as face_mesh:
    print("Erweiterte Merkmalsextraktion läuft. Drücke 'q' zum Beenden.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        # Startpunkt: Eine komplett schwarze Maske
        mask = np.zeros((h, w), dtype=np.uint8)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:

                # --- Schritt 1: Basis-Gesichtsform inkl. Hairline (WEISS malen) ---
                eye_center_y = (face_landmarks.landmark[33].y + face_landmarks.landmark[263].y) / 2.0
                eyebrow_center_y = (face_landmarks.landmark[55].y + face_landmarks.landmark[285].y) / 2.0
                forehead_offset = (eye_center_y - eyebrow_center_y) * 1.6

                polygon_points = []
                for idx in JAW_CONTOUR:
                    landmark = face_landmarks.landmark[idx]
                    if idx in FOREHEAD_TOP_KI:
                        x = int(landmark.x * w)
                        y = int((landmark.y - forehead_offset) * h)
                    else:
                        x = int(landmark.x * w)
                        y = int(landmark.y * h)
                    polygon_points.append([x, y])

                points_array = np.array(polygon_points, dtype=np.int32)
                cv2.fillPoly(mask, [points_array], 255)  # Gesichtsbereich wird weiß

                # --- Schritt 2: Merkmale basierend auf Booleans ausschneiden (SCHWARZ malen) ---

                if CUT_EYES:
                    left_eye_pts = get_pixel_points(face_landmarks, LEFT_EYE, w, h)
                    right_eye_pts = get_pixel_points(face_landmarks, RIGHT_EYE, w, h)
                    cv2.fillPoly(mask, [left_eye_pts], 0)
                    cv2.fillPoly(mask, [right_eye_pts], 0)

                if CUT_EYEBROWS:
                    left_brow_pts = get_pixel_points(face_landmarks, LEFT_EYEBROW, w, h)
                    right_brow_pts = get_pixel_points(face_landmarks, RIGHT_EYEBROW, w, h)
                    cv2.fillPoly(mask, [left_brow_pts], 0)
                    cv2.fillPoly(mask, [right_brow_pts], 0)

                if CUT_MOUTH:
                    mouth_pts = get_pixel_points(face_landmarks, MOUTH, w, h)
                    cv2.fillPoly(mask, [mouth_pts], 0)

                if CUT_BEARD_ZONE:
                    # Für den Bart schneiden wir den Bereich von der Nase abwärts bis zum Kinn aus
                    nose_bridge_y = int(face_landmarks.landmark[6].y * h)  # Punkt auf der Nase als Obergrenze
                    beard_pts = get_pixel_points(face_landmarks, BEARD_ZONE, w, h)

                    # Wir erstellen eine temporäre Maske nur für den Bart, um sie sauber abzuschneiden
                    beard_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(beard_mask, [beard_pts], 255)
                    # Alles oberhalb der Nase in der Bart-Maske ignorieren
                    beard_mask[0:nose_bridge_y, :] = 0

                    # Jetzt die berechnete Bart-Zone von der Hauptmaske abziehen (auf 0 setzen)
                    mask[beard_mask == 255] = 0

        # Maske auf das Kamerabild anwenden
        extracted_skin = cv2.bitwise_and(frame, frame, mask=mask)

        # Anzeigen
        cv2.imshow('Isolierte Gesichtshaut', extracted_skin)
        #cv2.imshow('Aktuelle Schablone', mask)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
