import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.signal import butter, filtfilt

# =====================================================================
# Steuerung der Darstellung
# =====================================================================
SHOW_TRIANGLES = False  # Zeichnet grüne Dreiecksnetz live aufs Gesicht
SHOW_CONTOURS = False  # Zeichnet Konturlinie (inkl. Hairline)
SHOW_GRAPH_PLOT = False  # Schaltet Matplotlib-Diagramm an/aus
CUT_FEATURES_FROM_SIGNAL = False  # Wenn True, fließen Augen/Mund NICHT in die Pulsberechnung ein


# Signalverarbeitung Funktionen
def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)


def calculate_bpm(signal_data, fs):
    n = len(signal_data)
    fft_data = np.abs(np.fft.rfft(signal_data))
    fft_freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    lower_bound, upper_bound = 45 / 60.0, 140 / 60.0
    valid_idx = np.where((fft_freqs >= lower_bound) & (fft_freqs <= upper_bound))

    if len(valid_idx) > 0 and len(valid_idx[0]) > 0:
        peak_idx = valid_idx[0][np.argmax(fft_data[valid_idx])]
        return round(fft_freqs[peak_idx] * 60.0, 1)
    return 0.0


# --- Matplotlib für Echtzeit-Diagramm ---
averages, timestamps, bpm_buffer = [], [], []
x_data, y_data = [], []

if SHOW_GRAPH_PLOT:
    plt.ion()
    fig, ax = plt.subplots()
    line, = ax.plot(x_data, y_data, 'g-', label='Puls-Wellenform (Gefiltert)')
    ax.set_title("Echtzeit rPPG Signal")
    ax.set_xlabel("Frames")
    ax.set_ylabel("Relatives Signal")
    ax.set_ylim(-1.5, 1.5)
    ax.legend()

# MediaPipe & Strukturen
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
cap = cv2.VideoCapture(0)

# Indizes
JAW_CONTOUR = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109]
FOREHEAD_TOP_KI = [10, 338, 297, 332, 284, 251, 54, 103, 67, 109]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
MOUTH = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]


def get_pixel_points(face_landmarks, indices, w, h):
    return np.array(
        [[int(face_landmarks.landmark[idx].x * w), int(face_landmarks.landmark[idx].y * h)] for idx in indices],
        dtype=np.int32)


frame_counter = 0
smoothed_bpm = 0.0
alpha = 0.05
text_pos = (30, 50)  # Standardposition falls Gesicht weg ist

with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5,
                           min_tracking_confidence=0.5) as face_mesh:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        h, w, _ = frame.shape
        display_frame = frame.copy()

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        mask = np.zeros((h, w), dtype=np.uint8)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:

                # --- 1. OPTISCHES FEEDBACK-OVERLAYS ---
                if SHOW_TRIANGLES:
                    mp_drawing.draw_landmarks(
                        image=display_frame, landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION, landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                    )

                # --- 2. HAUT-MASKE IM HINTERGRUND RECHNEN ---
                eye_center_y = (face_landmarks.landmark[33].y + face_landmarks.landmark[263].y) / 2.0
                eyebrow_center_y = (face_landmarks.landmark[66].y + face_landmarks.landmark[296].y) / 2.0
                forehead_offset = (eye_center_y - eyebrow_center_y) * 1.6

                polygon_points, contour_preview_points = [], []
                for idx in JAW_CONTOUR:
                    landmark = face_landmarks.landmark[idx]
                    is_forehead = idx in FOREHEAD_TOP_KI

                    x_p, y_p = int(landmark.x * w), int(
                        (landmark.y - forehead_offset) * h if is_forehead else landmark.y * h)
                    polygon_points.append([x_p, y_p])

                    if SHOW_CONTOURS:
                        contour_preview_points.append((x_p, y_p))

                if SHOW_CONTOURS and len(contour_preview_points) > 1:
                    pts_arr = np.array(contour_preview_points, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(display_frame, [pts_arr], isClosed=True, color=(255, 255, 0), thickness=2)

                cv2.fillPoly(mask, [np.array(polygon_points, dtype=np.int32)], 255)

                if CUT_FEATURES_FROM_SIGNAL:
                    cv2.fillPoly(mask, [get_pixel_points(face_landmarks, LEFT_EYE, w, h)], 0)
                    cv2.fillPoly(mask, [get_pixel_points(face_landmarks, RIGHT_EYE, w, h)], 0)
                    cv2.fillPoly(mask, [get_pixel_points(face_landmarks, LEFT_EYEBROW, w, h)], 0)
                    cv2.fillPoly(mask, [get_pixel_points(face_landmarks, RIGHT_EYEBROW, w, h)], 0)
                    cv2.fillPoly(mask, [get_pixel_points(face_landmarks, MOUTH, w, h)], 0)

                # --- 3. DYNAMISCHES TRACKING DES TEXTFELDES ---
                highest_y = min([p[1] for p in polygon_points])
                center_x = int(face_landmarks.landmark[1].x * w)  # Punkt auf der Nase für x-Mitte
                text_pos = (max(10, center_x - 110), max(40, highest_y - 30))

            # --- 4. SIGNALAUSWERTUNG ---
            raw_green_channel = frame[:, :, 1]
            skin_green_values = raw_green_channel[mask == 255]

            if len(skin_green_values) > 0:
                mean_green = np.mean(skin_green_values)
                averages.append(mean_green)
                timestamps.append(time.time())

                if len(averages) > 150:
                    averages.pop(0)
                    timestamps.pop(0)

                if len(averages) >= 100:
                    total_time = timestamps[-1] - timestamps[0]  # KORRIGIERT: Index 0 hinzugefügt
                    fs = len(timestamps) / total_time if total_time > 0 else 30.0
                    detrended_signal = np.array(averages) - np.mean(averages)

                    try:
                        filtered_signal = butter_bandpass_filter(detrended_signal, 0.75, 2.3, fs, order=4)
                        raw_bpm = calculate_bpm(filtered_signal, fs)

                        if raw_bpm > 0:
                            bpm_buffer.append(raw_bpm)
                            if len(bpm_buffer) > 20: bpm_buffer.pop(0)

                            median_bpm = np.median(bpm_buffer)
                            smoothed_bpm = median_bpm if smoothed_bpm == 0.0 else (alpha * median_bpm) + (
                                        (1 - alpha) * smoothed_bpm)

                        # Graph-Daten nur verarbeiten und anzeigen, wenn der Schalter aktiv ist
                        if SHOW_GRAPH_PLOT:
                            frame_counter += 1
                            x_data.append(frame_counter)
                            y_data.append(filtered_signal[-1])

                            if len(x_data) > 100:
                                x_data.pop(0)
                                y_data.pop(0)

                            line.set_data(x_data, y_data)
                            ax.set_xlim(max(0, frame_counter - 100), frame_counter + 5)
                            ax.set_title(f"rPPG Signal - Gefilterter Puls: {round(smoothed_bpm)} BPM")
                            fig.canvas.flush_events()
                    except ValueError:
                        pass

            # Text-Overlay zeichnen
            if smoothed_bpm > 0:
                cv2.putText(display_frame, f"PULS: {round(smoothed_bpm)} BPM", (text_pos[0] + 2, text_pos[1] + 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(display_frame, f"PULS: {round(smoothed_bpm)} BPM", text_pos,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow('Uni-Projekt: Beruehrungslose Herzfrequenzmessung', display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

if SHOW_GRAPH_PLOT:
    plt.ioff()
    plt.close()
cap.release()
cv2.destroyAllWindows()
