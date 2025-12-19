import cv2
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime

print("Attendance system started")

KNOWN_FACES_DIR = "known_faces"

known_encodings = []
known_names = []
known_regnos = []

# -------- LOAD KNOWN FACES --------
for folder in os.listdir(KNOWN_FACES_DIR):
    folder_path = os.path.join(KNOWN_FACES_DIR, folder)
    if not os.path.isdir(folder_path):
        continue

    try:
        reg_no, name = folder.split("_", 1)
    except ValueError:
        continue

    for file in os.listdir(folder_path):
        if file.lower().endswith(".jpg"):
            img_path = os.path.join(folder_path, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

            enc = face_recognition.face_encodings(rgb)
            if enc:
                known_encodings.append(enc[0])
                known_names.append(name)
                known_regnos.append(reg_no)

print("Students loaded:", len(set(known_regnos)))

# -------- INITIALIZE ATTENDANCE --------
attendance = {(r, n): "Absent" for r, n in zip(known_regnos, known_names)}

# -------- CAMERA --------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("Camera running... Press 'q' to finish")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

    locations = face_recognition.face_locations(rgb, model="hog")
    encodings = face_recognition.face_encodings(rgb, locations)

    for enc, loc in zip(encodings, locations):
        matches = face_recognition.compare_faces(known_encodings, enc, tolerance=0.5)

        top, right, bottom, left = loc

        if True in matches:
            i = matches.index(True)
            reg = known_regnos[i]
            name = known_names[i]

            # MARK PRESENT
            attendance[(reg, name)] = "Present"

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, f"{reg} - {name}",
                        (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2)
        else:
            # UNKNOWN PERSON
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
            cv2.putText(frame, "Unknown - Not a Student",
                        (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# -------- SAVE CSV --------
with open("attendance.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Reg No", "Name", "Status", "Time"])
    time_now = datetime.now().strftime("%H:%M:%S")

    for (reg, name), status in attendance.items():
        writer.writerow([reg, name, status, time_now])

print("Attendance saved successfully")
print("Program finished")

