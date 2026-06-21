import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.signal import butter, filtfilt


# --- Signalverarbeitung Funktionen ---
def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y


def calculate_bpm(signal_data, fs):
    n = len(signal_data)
    fft_data = np.abs(np.fft.rfft(signal_data))
    fft_freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    # Menschlicher Pulsbereich enger fassen für Uni-Projekt (ca. 45 bis 140 BPM für sitzende Personen)
    lower_bound = 45 / 60.0
    upper_bound = 140 / 60.0

    valid_idx = np.where((fft_freqs >= lower_bound) & (fft_freqs <= upper_bound))

    if len(valid_idx) > 0 and len(valid_idx[0]) > 0:
        peak_idx = valid_idx[0][np.argmax(fft_data[valid_idx])]
        bpm = fft_freqs[peak_idx] * 60.0
        return round(bpm, 1)
    return 0.0


# --- Matplotlib für Echtzeit-Diagramm vorbereiten ---
averages = []
timestamps = []
bpm_buffer = []  # NEU: Speichert die letzten BPM-Rohwerte für den Median-Filter

plt.ion()
fig, ax = plt.subplots()
x_data = []
y_data = []
line, = ax.plot(x_data, y_data, 'g-', label='Puls-Wellenform (Gefiltert)')
ax.set_title("Echtzeit rPPG Signal")
ax.set_xlabel("Frames")
ax.set_ylabel("Relatives Signal")
ax.set_ylim(-1.5, 1.5)
ax.legend()

# --- Steuerung für das Uni-Projekt (Booleans) ---
CUT_EYES = True
CUT_EYEBROWS = True
CUT_MOUTH = True
CUT_BEARD_ZONE = False

# MediaPipe initialisieren
mp_face_mesh = mp.solutions.face_mesh
cap = cv2.VideoCapture(0)

# Indizes für Konturen
JAW_CONTOUR = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
               149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
FOREHEAD_TOP_KI = [10, 338, 297, 332, 284, 251, 54, 103, 67, 109]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
MOUTH = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
BEARD_ZONE = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
              356, 389, 251]


def get_pixel_points(face_landmarks, indices, w, h):
    points = []
    for idx in indices:
        landmark = face_landmarks.landmark[idx]
        points.append([int(landmark.x * w), int(landmark.y * h)])
    return np.array(points, dtype=np.int32)


frame_counter = 0
smoothed_bpm = 0.0  # Gequetschter, biologisch gedämpfter BPM-Wert
alpha = 0.05  # Dämpfungsfaktor (niedriger = träger/stabiler, höher = reagiert schneller)

with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5,
                           min_tracking_confidence=0.5) as face_mesh:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        mask = np.zeros((h, w), dtype=np.uint8)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                eye_center_y = (face_landmarks.landmark[33].y + face_landmarks.landmark[263].y) / 2.0
                eyebrow_center_y = (face_landmarks.landmark[66].y + face_landmarks.landmark[296].y) / 2.0
                forehead_offset = (eye_center_y - eyebrow_center_y) * 1.6

                polygon_points = []
                for idx in JAW_CONTOUR:
                    landmark = face_landmarks.landmark[idx]
                    y_calc = int((landmark.y - forehead_offset) * h) if idx in FOREHEAD_TOP_KI else int(landmark.y * h)
                    polygon_points.append([int(landmark.x * w), y_calc])

                cv2.fillPoly(mask, [np.array(polygon_points, dtype=np.int32)], 255)

                if CUT_EYES:
                    cv2.fillPoly(mask, [get_pixel_points(face_landmarks, LEFT_EYE, w, h)], 0)
                    cv2.fillPoly(mask, [get_pixel_points(face_landmarks, RIGHT_EYE, w, h)], 0)
                if CUT_EYEBROWS:
                    cv2.fillPoly(mask, [get_pixel_points(face_landmarks, LEFT_EYEBROW, w, h)], 0)
                    cv2.fillPoly(mask, [get_pixel_points(face_landmarks, RIGHT_EYEBROW, w, h)], 0)
                if CUT_MOUTH:
                    cv2.fillPoly(mask, [get_pixel_points(face_landmarks, MOUTH, w, h)], 0)
                if CUT_BEARD_ZONE:
                    nose_bridge_y = int(face_landmarks.landmark[6].y * h)
                    beard_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(beard_mask, [get_pixel_points(face_landmarks, BEARD_ZONE, w, h)], 255)
                    beard_mask[0:nose_bridge_y, :] = 0
                    mask[beard_mask == 255] = 0

            # --- Signalerfassung ---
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
                    total_time = timestamps[-1] - timestamps[0]
                    fs = len(timestamps) / total_time if total_time > 0 else 30.0
                    detrended_signal = np.array(averages) - np.mean(averages)

                    try:
                        filtered_signal = butter_bandpass_filter(detrended_signal, 0.75, 2.3, fs, order=4)
                        raw_bpm = calculate_bpm(filtered_signal, fs)

                        if raw_bpm > 0:
                            bpm_buffer.append(raw_bpm)
                            if len(bpm_buffer) > 15:  # Letzte 15 Messungen betrachten
                                bpm_buffer.pop(0)

                            # NEU 1: Median-Filter eliminiert Blinzel-Ausreißer komplett
                            median_bpm = np.median(bpm_buffer)

                            # NEU 2: Exponentielle Glättung verhindert nervöses Springen
                            if smoothed_bpm == 0.0:
                                smoothed_bpm = median_bpm
                            else:
                                smoothed_bpm = (alpha * median_bpm) + ((1 - alpha) * smoothed_bpm)

                        frame_counter += 1
                        x_data.append(frame_counter)
                        y_data.append(filtered_signal[-1])

                        if len(x_data) > 100:
                            x_data.pop(0)
                            y_data.pop(0)

                        line.set_data(x_data, y_data)
                        ax.set_xlim(max(0, frame_counter - 100), frame_counter + 5)
                        ax.set_title(f"rPPG Signal - Gefilterter Puls: {round(smoothed_bpm, 1)} BPM")
                        fig.canvas.flush_events()
                    except ValueError:
                        pass

        # Visuelle Ausgabe
        extracted_skin = cv2.bitwise_and(frame, frame, mask=mask)
        green_display = np.zeros_like(extracted_skin)
        green_display[:, :, 1] = extracted_skin[:, :, 1]

        cv2.putText(green_display, f"Herzrate: {round(smoothed_bpm)} BPM", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow('Isolierte Gesichtshaut (Gruen-Ansicht)', green_display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

plt.ioff()
plt.close()
cap.release()
cv2.destroyAllWindows()
