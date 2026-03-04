import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    # correct mirror effect
    frame = cv2.flip(frame, 1)

    if not ret:
        break

    height, width, _ = frame.shape

    results = model(frame, verbose=False)

    detections = results[0].boxes

    for box in detections:

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        confidence = float(box.conf[0])

        if confidence < 0.5:
            continue

        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        # object center
        center_x = (x1 + x2) / 2

        # direction detection
        if center_x < width / 3:
            direction = "LEFT"

        elif center_x < 2 * width / 3:
            direction = "CENTER"

        else:
            direction = "RIGHT"

        # bounding box area
    area = (x2 - x1) * (y2 - y1)

    # proximity estimation
    if area < 5000:
        proximity = "FAR"
    elif area < 20000:
        proximity = "MEDIUM"
    else:
        proximity = "CLOSE"

    print(f"{class_name} | Conf:{confidence:.2f} | {direction} | {proximity}")

    annotated_frame = results[0].plot()

    cv2.imshow("Assistive Navigation", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()