from ultralytics import YOLO
import cv2
import numpy as np
import os
from datetime import datetime
import time
import winsound  # for beep sound on Windows

# Load YOLOv8 segmentation model
model = YOLO('yolov8n-seg.pt')  # segmentation model

# Create folder to save photos
if not os.path.exists('selfies'):
    os.makedirs('selfies')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

photo_taken = False
countdown_time = 3  # 3 seconds countdown
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    person_count = 0
    person_mask = None
    person_box = None

    for i, box in enumerate(results[0].boxes):
        cls = int(box.cls[0].item())
        if model.names[cls] == 'person':
            person_count += 1
            person_box = box.xyxy[0].tolist()
            if hasattr(results[0], 'masks') and results[0].masks.data is not None:
                person_mask = results[0].masks.data[i].cpu().numpy()

    if person_count == 1 and person_box and person_mask is not None:
        x1, y1, x2, y2 = map(int, person_box)
        person_crop = frame[y1:y2, x1:x2]
        mask_crop = person_mask[y1:y2, x1:x2]

        mask_crop_3ch = np.stack([mask_crop]*3, axis=-1).astype(np.uint8) * 255
        white_bg = np.ones_like(person_crop, dtype=np.uint8) * 255
        person_fg = cv2.bitwise_and(person_crop, mask_crop_3ch)
        mask_inv = cv2.bitwise_not(mask_crop_3ch)
        white_bg_masked = cv2.bitwise_and(white_bg, mask_inv)
        final_passport = cv2.add(person_fg, white_bg_masked)

        passport_photo = cv2.resize(final_passport, (350, 450))

        annotated_frame = results[0].plot()
        cv2.putText(annotated_frame, "One person detected!", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        if not photo_taken:
            # Countdown
            for i in range(countdown_time, 0, -1):
                temp_frame = annotated_frame.copy()
                cv2.putText(temp_frame, f"Capturing in {i}", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
                cv2.imshow("Automated Passport Photo Booth", temp_frame)
                cv2.waitKey(1000)

            # Beep sound
            winsound.Beep(1000, 300)  # 1000 Hz, 300 ms
            # Save photo
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"selfies/passport_{timestamp}.png"
            cv2.imwrite(filename, passport_photo)
            cv2.putText(annotated_frame, "Passport Photo Taken!", (50, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            photo_taken = True

    else:
        warning_frame = frame.copy()
        if person_count == 0:
            message = "No person detected!"
        else:
            message = "Only 1 person allowed!"
        cv2.putText(warning_frame, message, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        annotated_frame = warning_frame
        photo_taken = False

    cv2.imshow("Automated Passport Photo Booth", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
