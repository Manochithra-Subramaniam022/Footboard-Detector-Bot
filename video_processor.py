import cv2
from ultralytics import YOLO

# This function contains your core detection logic, modified to save the output.
def process_video_for_bot(input_path, output_path):
    """
    Processes a video to detect bus violators and saves the annotated video.
    Returns the number of frames where a violation was detected.
    """
    model = YOLO('yolov8n.pt')
    cap = cv2.VideoCapture(input_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video at {input_path}")
        return 0

    # Get video properties to create the VideoWriter
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Initialize the VideoWriter to save the output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    violation_frames = 0 # Counter for frames with violations

    # --- Your detection logic settings ---
    VIOLATION_THRESHOLD = 0.30
    FRONT_ZONE_START_X_PERCENT, FRONT_ZONE_END_X_PERCENT, FRONT_ZONE_START_Y_PERCENT = 0.20, 0.40, 0.50
    REAR_ZONE_START_X_PERCENT, REAR_ZONE_END_X_PERCENT, REAR_ZONE_START_Y_PERCENT = 0.70, 1.0, 0.50
    # ------------------------------------

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0] # verbose=False keeps the console clean
        bus_boxes, person_boxes = [], []
        
        for box in results.boxes:
            class_id = int(box.cls[0])
            if class_id == 5: bus_boxes.append([int(i) for i in box.xyxy[0]])
            elif class_id == 0: person_boxes.append([int(i) for i in box.xyxy[0]])
        
        frame_has_violation = False
        if bus_boxes:
            bus_x1, bus_y1, bus_x2, bus_y2 = bus_boxes[0]
            bus_width, bus_height = bus_x2 - bus_x1, bus_y2 - bus_y1

            front_zone = [bus_x1 + int(bus_width * FRONT_ZONE_START_X_PERCENT), bus_y1 + int(bus_height * FRONT_ZONE_START_Y_PERCENT), bus_x1 + int(bus_width * FRONT_ZONE_END_X_PERCENT), bus_y2]
            rear_zone = [bus_x1 + int(bus_width * REAR_ZONE_START_X_PERCENT), bus_y1 + int(bus_height * REAR_ZONE_START_Y_PERCENT), bus_x1 + int(bus_width * REAR_ZONE_END_X_PERCENT), bus_y2]

            for person_box in person_boxes:
                front_overlap = calculate_overlap(person_box, front_zone)
                rear_overlap = calculate_overlap(person_box, rear_zone)
                
                if front_overlap > VIOLATION_THRESHOLD or rear_overlap > VIOLATION_THRESHOLD:
                    box_color, label = (0, 0, 255), "VIOLATION"
                    frame_has_violation = True
                else:
                    box_color, label = (0, 255, 0), "Person"
                
                px1, py1, px2, py2 = person_box
                cv2.rectangle(frame, (px1, py1), (px2, py2), box_color, 2)
                cv2.putText(frame, label, (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        if frame_has_violation:
            violation_frames += 1

        # Write the final frame to the output video file
        out.write(frame)

    # Clean up
    cap.release()
    out.release()
    return violation_frames

def calculate_overlap(person_box, zone_box):
    px1, py1, px2, py2 = person_box
    zx1, zy1, zx2, zy2 = zone_box
    person_area = (px2 - px1) * (py2 - py1)
    if person_area == 0: return 0
    inter_x1, inter_y1 = max(px1, zx1), max(py1, zy1)
    inter_x2, inter_y2 = min(px2, zx2), min(py2, zy2)
    intersection_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    return intersection_area / person_area