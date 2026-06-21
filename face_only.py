import cv2
import mediapipe as mp
import numpy as np

# MediaPipe initialisieren
mp_face_mesh = mp.solutions.face_mesh
cap = cv2.VideoCapture(0)

# Die offiziellen Indizes für die äußere Gesichtskontur (Wangen und Kinn)
# Wichtig: Wir lassen die flache Augenbrauen-Linie oben absichtlich offen,
# um sie gleich mathematisch nach oben zur echten Hairline zu verlängern!
JAW_CONTOUR = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
]

# Referenzpunkte für die Stirn-Berechnung (oberste Punkte der KI-Stirn)
FOREHEAD_TOP_KI = [54, 103, 67, 109, 10, 338, 297, 332, 284]

with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
) as face_mesh:
    print("Haut-Extraktion bis zur Hairline aktiv. Drücke 'q' zum Beenden.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        # 1. Leere schwarze Schablone erstellen
        mask = np.zeros((h, w), dtype=np.uint8)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:

                # 2. Berechne den Skalierungsfaktor (Abstand Augen zu Augenbrauen)
                # Das sorgt dafür, dass die Hairline mitwächst, wenn du näher an die Kamera gehst!
                eye_center_y = (face_landmarks.landmark[159].y + face_landmarks.landmark[386].y) / 2.0
                eyebrow_center_y = (face_landmarks.landmark[52].y + face_landmarks.landmark[282].y) / 2.0
                forehead_offset = (eye_center_y - eyebrow_center_y) * 1.6  # Faktor für Stirnhöhe

                polygon_points = []

                # 3. Wir gehen durch die Kinn- und Wangenkurve (echte KI-Punkte)
                for idx in JAW_CONTOUR:
                    landmark = face_landmarks.landmark[idx]

                    # Wenn der Punkt im oberen Stirnbereich liegt, rechnen wir ihn zur Hairline hoch
                    if idx in FOREHEAD_TOP_KI:
                        x = int(landmark.x * w)
                        y = int((landmark.y - forehead_offset) * h)  # Schiebt die Punkte hoch zur Hairline
                    else:
                        x = int(landmark.x * w)
                        y = int(landmark.y * h)

                    polygon_points.append([x, y])

                # Punkte für OpenCV vorbereiten
                #points_array = np.array(polygon_points, dtype=np.int32)

                # 4. Schablone mit der erweiterten Form weiß ausfüllen
                #cv2.fillPoly(mask, [points_array], 255)

        # 5. Maske auf das Originalbild anwenden
        extracted_skin = cv2.bitwise_and(frame, frame, mask=mask)

        # Live-Ergebnisse anzeigen
        cv2.imshow('Nur Gesichtshaut (bis Hairline)', extracted_skin)
        #cv2.imshow('Berechnete Schablone', mask)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
