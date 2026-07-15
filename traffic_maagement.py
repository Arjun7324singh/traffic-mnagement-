import cv2
from ultralytics import YOLO

# Load the pre-trained YOLOv8 model (automatically downloads on first run)
model = YOLO("yolov8n.pt") 

# Open the live camera feed (0 is usually the built-in webcam)
# You can replace 0 with a string path to a video file, e.g., "traffic.mp4"
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video feed.")
    exit()

print("Press 'q' to quit the live feed.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 object detection on the live frame
    # conf=0.4 means it only shows objects it is at least 40% sure about
    results = model(frame, conf=0.4, verbose=False)
    
    # Extract the first result object
    result = results[0]
    
    # Draw the default bounding boxes and labels onto the frame
    annotated_frame = result.plot()
    
    # Loop through detected items to look for specific vehicles or ambulances
    for box in result.boxes:
        class_id = int(box.cls[0])
        label = model.names[class_id]
        
        # Note: Standard YOLO models group 'ambulance' under 'truck' or 'car'.
        # We can scan the text label or check specific targets.
        if label in ["car", "bus", "motorcycle", "bicycle", "truck"]:
            # Example logic: you can add a hook here to trigger your traffic light!
            if label == "truck":
                # Simple check: Visual notification for potential large/emergency vehicles
                cv2.putText(annotated_frame, "Priority Vehicle / Truck Detected!", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Display the live window with recognitions
    cv2.imshow("Live Traffic Recognizer", annotated_frame)

    # Break the loop if 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up and close windows
cap.release()
cv2.destroyAllWindows()
