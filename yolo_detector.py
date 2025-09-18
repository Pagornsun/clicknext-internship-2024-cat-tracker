from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator
import cv2
import numpy as np

# Load YOLO model
model = YOLO("yolov8n.pt")

# Dictionary to store tracking history
track_history = {}

# Your name and internship info
WATERMARK = "Pagornsun Clicknext-Internship-2024"


def draw_boxes(frame, boxes):
    """Draw detected bounding boxes on image frame"""
    annotator = Annotator(frame)

    for box in boxes:
        class_id = int(box.cls.item())
        class_name = model.names[class_id]

        if class_name.lower() != "cat":
            continue

        # Get bounding box
        coordinator = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = coordinator

        # Get center point for tracking
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        # Get tracking ID
        if box.id is not None:
            track_id = int(box.id.item())
        else:
            track_id = 0

        # Append to history
        if track_id not in track_history:
            track_history[track_id] = []
        track_history[track_id].append((cx, cy))

        # Limit the tracking line length
        if len(track_history[track_id]) > 30:
            track_history[track_id].pop(0)

        # Draw tracking line
        pts = np.array(track_history[track_id], dtype=np.int32)
        if len(pts) > 1:
            cv2.polylines(frame, [pts], isClosed=False, color=(255, 0, 0), thickness=2)

        # Draw bounding box
        label = f"{class_name} {track_id}"
        annotator.box_label(box=coordinator, label=label, color=(255, 0, 0))  # Blue color

    return annotator.result()


def detect_object(frame):
    """Detect object from image frame"""

    # Get class ID of "cat"
    cat_class_id = None
    for cls_id, cls_name in model.names.items():
        if cls_name.lower() == "cat":
            cat_class_id = cls_id
            break

    if cat_class_id is None:
        print("Error: 'cat' class not found in model.")
        return frame

    # Detect only cats
    results = model.track(frame, persist=True, classes=[cat_class_id], verbose=False)

    for result in results:
        frame = draw_boxes(frame, result.boxes)

    return frame



if __name__ == "__main__":
    video_path = "CatZoomies.mp4"
    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        # Read image frame
        ret, frame = cap.read()

        if not ret:
            break

        # Detect cats in the frame
        frame_result = detect_object(frame)

        # Add watermark at top-right corner
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        thickness = 2
        text_size, _ = cv2.getTextSize(WATERMARK, font, font_scale, thickness)
        text_w, text_h = text_size
        x = frame.shape[1] - text_w - 10
        y = text_h + 10
        cv2.putText(frame_result, WATERMARK, (x, y), font, font_scale, (255, 0, 0), thickness)

        # Show result
        cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
        cv2.imshow("Video", frame_result)

        # Press ESC to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
