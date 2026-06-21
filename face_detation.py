import cv2
import mediapipe as mp

# MediaPipe-Komponenten laden
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Webcam-Feed starten
cap = cv2.VideoCapture(0)

# Face-Mesh-Modell initialisieren
with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,  # Aktiviert die präzisen Zusatzpunkte
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
) as face_mesh:
    print("Erweitertes Face Mesh aktiv (inkl. Hairline). Drücke 'q' zum Beenden.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Bild in RGB konvertieren
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # 1. Das normale Dreiecksnetz zeichnen (endet über den Augen)
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )

                # NEU: 2. Die äußere Konturlinie bis zur Hairline drüberzeichnen
                # Wir nutzen hier einen dicken, blauen Neon-Stil für die obere Stirnpartie
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing.DrawingSpec(
                        color=(255, 255, 0),  # Cyan/Blau-Ton im BGR-Format
                        thickness=2,  # Etwas dickere Linie für den Umriss
                        circle_radius=1
                    )
                )

        # Live-Bild anzeigen
        cv2.imshow('Erweitertes Face Mesh (Hairline)', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
