import cv2
from ultralytics import YOLO

# Load the YOLOv8 model
model = YOLO('yolov8n.pt')

# Open the video file
video_path = 'test_bus1.mp4' # <-- Changed this line
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not open video at {video_path}")
    exit()

# Set a threshold for violation (e.g., 30% of the body in a zone)
VIOLATION_THRESHOLD = 0.30

# --- TUNE THESE VALUES ---
# These percentages define the location of the danger zones relative to the bus.
# Adjust them to perfectly match the doors on the bus in your video.
# --- Front Door Zone ---
FRONT_ZONE_START_X_PERCENT = 0.20 # Starts at 20% of the bus's width from the front
FRONT_ZONE_END_X_PERCENT = 0.40   # Ends at 40%
FRONT_ZONE_START_Y_PERCENT = 0.50 # Starts halfway down the bus's height

# --- Rear Door Zone ---
REAR_ZONE_START_X_PERCENT = 0.70  # Starts at 70% of the bus's width
REAR_ZONE_END_X_PERCENT = 1.0     # Ends at the back of the bus (100%)
REAR_ZONE_START_Y_PERCENT = 0.50  # Starts halfway down the bus's height
# -------------------------

def calculate_overlap(person_box, zone_box):
    """Calculates the percentage of the person's box that overlaps with a zone box."""
    px1, py1, px2, py2 = person_box
    zx1, zy1, zx2, zy2 = zone_box
    
    person_area = (px2 - px1) * (py2 - py1)
    if person_area == 0:
        return 0

    # Calculate intersection area
    inter_x1 = max(px1, zx1)
    inter_y1 = max(py1, zy1)
    inter_x2 = min(px2, zx2)
    inter_y2 = min(py2, zy2)
    
    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    intersection_area = inter_width * inter_height
    
    return intersection_area / person_area

# Loop through the video frames
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]
    bus_boxes = []
    person_boxes = []
    for box in results.boxes:
        class_id = int(box.cls[0])
        if class_id == 5: # Bus
            bus_boxes.append([int(i) for i in box.xyxy[0]])
        elif class_id == 0: # Person
            person_boxes.append([int(i) for i in box.xyxy[0]])

    if bus_boxes:
        bus_x1, bus_y1, bus_x2, bus_y2 = bus_boxes[0]
        bus_width = bus_x2 - bus_x1
        bus_height = bus_y2 - bus_y1

        # Calculate coordinates for both danger zones
        front_zone = [
            bus_x1 + int(bus_width * FRONT_ZONE_START_X_PERCENT),
            bus_y1 + int(bus_height * FRONT_ZONE_START_Y_PERCENT),
            bus_x1 + int(bus_width * FRONT_ZONE_END_X_PERCENT),
            bus_y2
        ]
        rear_zone = [
            bus_x1 + int(bus_width * REAR_ZONE_START_X_PERCENT),
            bus_y1 + int(bus_height * REAR_ZONE_START_Y_PERCENT),
            bus_x1 + int(bus_width * REAR_ZONE_END_X_PERCENT),
            bus_y2
        ]
        
        # --- (Optional) Draw zones for tuning. Remove later for clean output ---
        cv2.rectangle(frame, (front_zone[0], front_zone[1]), (front_zone[2], front_zone[3]), (255, 0, 0), 2) # Blue
        cv2.putText(frame, "Front Zone", (front_zone[0], front_zone[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        cv2.rectangle(frame, (rear_zone[0], rear_zone[1]), (rear_zone[2], rear_zone[3]), (255, 0, 255), 2) # Purple
        cv2.putText(frame, "Rear Zone", (rear_zone[0], rear_zone[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        # --------------------------------------------------------------------------

        for person_box in person_boxes:
            front_overlap = calculate_overlap(person_box, front_zone)
            rear_overlap = calculate_overlap(person_box, rear_zone)
            
            # Check if the person is in EITHER zone
            if front_overlap > VIOLATION_THRESHOLD or rear_overlap > VIOLATION_THRESHOLD:
                box_color, label = (0, 0, 255), "VIOLATION" # Red
            else:
                box_color, label = (0, 255, 0), "Person" # Green
            
            px1, py1, px2, py2 = person_box
            cv2.rectangle(frame, (px1, py1), (px2, py2), box_color, 2)
            cv2.putText(frame, label, (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

    cv2.imshow("BusSafeRide - Dual Zone Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()