import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)
avg_service_time = 2

# Ask for role at the start
role_input = input("Enter your role (u for user / a for admin): ").strip().lower()
if role_input == "u":
    role = "user"
elif role_input == "a":
    role = "admin"
else:
    print("Invalid input, defaulting to user mode.")
    role = "user"

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera error")
        break

    results = model(frame)
    person_count = 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if model.names[cls] == "person":
                person_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    waiting_time = person_count * avg_service_time

    # Decide status
    if person_count > 10:
        status = "Open New Counter"
    elif person_count >= 5:
        status = "Moderate Queue"
    else:
        status = "Short Queue"

    # Role-based display directly on camera panel
    if role == "user":
        cv2.putText(frame, f"People: {person_count}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.putText(frame, f"Wait Time: {waiting_time} min", (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)

    elif role == "admin":
        cv2.putText(frame, f"People: {person_count}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        cv2.putText(frame, f"Status: {status}", (50, 100),
                    cv2.FONT_HERSHEY_COMPLEX, 1.5, (0, 0, 255), 3)

    cv2.imshow("Smart Queue Demo", frame)

    if cv2.waitKey(1) == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()