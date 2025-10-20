from ultralytics import YOLO
import cv2

model = YOLO('yolov8n.pt')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame")
        break

    results = model(frame)

    person_count = 0
    for box in results[0].boxes:
        cls = int(box.cls[0].item())
        if model.names[cls] == 'person':
            person_count += 1

    if person_count == 1:
        annotated_frame = results[0].plot()
        cv2.imshow("One-Person Only", annotated_frame)
    else:
        warning_frame = frame.copy()
        if person_count == 0:
            message = "No person detected!"
        else:
            message = "Only 1 person allowed!"
        cv2.putText(warning_frame, message, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        cv2.imshow("One-Person Only", warning_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
