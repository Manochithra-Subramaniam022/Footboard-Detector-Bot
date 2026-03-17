import cv2
from ultralytics import YOLO

def process_video(input_video_path, output_video_path):
    """
    Processes a video to detect bus footboard violators and saves the result.
    Returns the count of detected violations.
    """
    # Load the YOLOv8 model
    model = YOLO('yolov8n.pt')

    # Open the video file
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video at {input_video_path}")
        return 0

    # Get video properties for the writer
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Or 'XVID'
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

    # --- Violation Detection Logic ---
    VIOLATION_THRESHOLD = 0.30
    violation_count = 0

    # Door zone percentages
    FRONT_ZONE_START_X_PERCENT, FRONT_ZONE_END_X_PERCENT, FRONT_ZONE_START_Y_PERCENT = 0.20, 0.40, 0.50
    REAR_ZONE_START_X_PERCENT, REAR_ZONE_END_X_PERCENT, REAR_ZONE_START_Y_PERCENT = 0.70, 1.0, 0.50

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0] # Set verbose=False for cleaner output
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
            bus_width, bus_height = bus_x2 - bus_x1, bus_y2 - bus_y1

            # Define danger zones based on the detected bus
            front_zone = [bus_x1 + int(bus_width * FRONT_ZONE_START_X_PERCENT), bus_y1 + int(bus_height * FRONT_ZONE_START_Y_PERCENT), bus_x1 + int(bus_width * FRONT_ZONE_END_X_PERCENT), bus_y2]
            rear_zone = [bus_x1 + int(bus_width * REAR_ZONE_START_X_PERCENT), bus_y1 + int(bus_height * REAR_ZONE_START_Y_PERCENT), bus_x1 + int(bus_width * REAR_ZONE_END_X_PERCENT), bus_y2]

            for person_box in person_boxes:
                # This overlap calculation function should be defined if not already
                # For simplicity, let's assume it exists and works as in your script
                front_overlap = calculate_overlap(person_box, front_zone)
                rear_overlap = calculate_overlap(person_box, rear_zone)

                if front_overlap > VIOLATION_THRESHOLD or rear_overlap > VIOLATION_THRESHOLD:
                    box_color, label = (0, 0, 255), "VIOLATION" # Red
                    violation_count += 1
                else:
                    box_color, label = (0, 255, 0), "Person" # Green

                px1, py1, px2, py2 = person_box
                cv2.rectangle(frame, (px1, py1), (px2, py2), box_color, 2)
                cv2.putText(frame, label, (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        # Write the processed frame to the output file
        out.write(frame)

    # Release everything when done
    cap.release()
    out.release()
    print(f"Video processing complete. Output saved to {output_video_path}")
    return violation_count

def calculate_overlap(person_box, zone_box):
    px1, py1, px2, py2 = person_box
    zx1, zy1, zx2, zy2 = zone_box
    person_area = (px2 - px1) * (py2 - py1)
    if person_area == 0: return 0
    inter_x1, inter_y1 = max(px1, zx1), max(py1, zy1)
    inter_x2, inter_y2 = min(px2, zx2), min(py2, zy2)
    intersection_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    return intersection_area / person_area


# --- Main execution block to test the function ---
if __name__ == "__main__":
    input_file = 'test_bus.mp4'
    output_file = 'output.mp4'
    violations = process_video(input_file, output_file)
    print(f"Total violations detected: {violations}")