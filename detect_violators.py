import cv2
from ultralytics import YOLO
import numpy as np

# Load the pre-trained YOLOv8 model
model = YOLO('yolov8n.pt')

# --- IMPORTANT: DEFINE YOUR REGION OF INTEREST (ROI) ---
# This is a rectangle defined by two points: (x1, y1) for the top-left corner
# and (x2, y2) for the bottom-right corner.
# YOU MUST ADJUST THESE COORDINATES FOR YOUR SPECIFIC VIDEO.
# Use a tool like MS Paint or any image editor to find the coordinates.
# A good starting point might be a rectangle covering the bus doorway/footboard.
ROI_ZONE = np.array([
    (500, 200),  # Top-left corner of the danger zone
    (800, 700)   # Bottom-right corner of the danger zone
], np.int32)


# Define colors for the boxes (in BGR format)
SAFE_COLOR = (0, 255, 0)      # Green
VIOLATOR_COLOR = (0, 0, 255) # Red

# --- Video Processing ---
video_path = 'test_bus.mp4'
cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # --- Draw the ROI zone on the frame for visualization ---
    cv2.polylines(frame, [ROI_ZONE], isClosed=True, color=(255, 0, 0), thickness=2)

    # Run YOLOv8 inference on the frame
    results = model(frame)

    # Loop through each detected object in the results
    for result in results:
        for box in result.boxes:
            # Check if the detected object is a person (class ID 0)
            if int(box.cls) == 0:
                # Get the coordinates of the bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # --- The Core Logic ---
                # Find the bottom center point of the person's bounding box
                person_bottom_center = (int((x1 + x2) / 2), y2)

                # Check if this point is inside the ROI polygon
                is_violator = cv2.pointPolygonTest(ROI_ZONE, person_bottom_center, False) >= 0

                if is_violator:
                    color = VIOLATOR_COLOR
                    label = "Violator"
                else:
                    color = SAFE_COLOR
                    label = "Safe"

                # --- Draw the bounding box and label on the frame ---
                # Draw the rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                # Draw the label background
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)


    # Display the annotated frame
    cv2.imshow("Bus Footboard Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()