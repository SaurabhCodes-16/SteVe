import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO
import json

# ---------------------------------------
# Classes for Scene Graph & Objects
# ---------------------------------------
class SceneObject:
    def __init__(self, obj_id, label, bbox):
        self.obj_id = obj_id
        self.label = label
        self.bbox = bbox

class Triplet:
    def __init__(self, subject, predicate, obj):
        self.subject = subject
        self.predicate = predicate
        self.obj = obj

class SceneGraph:
    def __init__(self, frame_number):
        self.frame_number = frame_number
        self.objects = []
        self.triplets = []

    def add_object(self, obj):
        self.objects.append(obj)

    def add_triplet(self, triplet):
        self.triplets.append(triplet)

    def __repr__(self):
        return f"Frame {self.frame_number}: {len(self.objects)} objects, {len(self.triplets)} triplets"

# ---------------------------------------
# Frame Extraction from Video
# ---------------------------------------
def extract_frames(video_path, skip=1):
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % skip == 0:
            frames.append((frame_idx, frame.copy()))
        frame_idx += 1

    cap.release()
    return frames

# ---------------------------------------
# Object Detection using YOLOv8
# ---------------------------------------
model = YOLO("yolov8n.pt")  # Pretrained small model

def detect_objects(frame):
    results = model.predict(source=frame, conf=0.5, verbose=False)
    detections = []
    for box in results[0].boxes.data:
        x1, y1, x2, y2, conf, cls = box.tolist()
        label = model.names[int(cls)]
        detections.append({
            "label": label,
            "bbox": (int(x1), int(y1), int(x2), int(y2))
        })
    return detections

# ---------------------------------------
# Visualize Frame + Bounding Boxes
# ---------------------------------------
def show_frame_with_boxes(frame, tracked_objects, scale=0.5):
    for obj in tracked_objects:
        x1, y1, x2, y2 = obj.bbox
        text = f"{obj.obj_id}: {obj.label}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Resize frame before showing
    width = int(frame.shape[1] * scale)
    height = int(frame.shape[0] * scale)
    resized_frame = cv2.resize(frame, (width, height))
    
    cv2.imshow("Frame", resized_frame)
    cv2.waitKey(500)  # Show frame for 0.5 sec
    cv2.destroyAllWindows()
# ---------------------------------------
# IOU for Matching Objects Across Frames
# ---------------------------------------
def iou(box1, box2):
    x1, y1, x2, y2 = box1
    x1b, y1b, x2b, y2b = box2

    xi1 = max(x1, x1b)
    yi1 = max(y1, y1b)
    xi2 = min(x2, x2b)
    yi2 = min(y2, y2b)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2b - x1b) * (y2b - y1b)
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area != 0 else 0


def calculate_distance(bbox1, bbox2):
    x1, y1, x2, y2 = bbox1
    x1b, y1b, x2b, y2b = bbox2
    cx1, cy1 = (x1 + x2) / 2, (y1 + y2) / 2
    cx2, cy2 = (x1b + x2b) / 2, (y1b + y2b) / 2
    return np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)


# ---------------------------------------
# Simple Relation Inference Logic
# ---------------------------------------
def infer_relation(bbox1, bbox2, camera_angle="default"):
    x1, y1, x2, y2 = bbox1
    x1b, y1b, x2b, y2b = bbox2

    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2b - x1b) * (y2b - y1b)
    if area1 <= 0 or area2 <= 0:
        return "next_to"

    # Compute intersection area
    xi1 = max(x1, x1b)
    yi1 = max(y1, y1b)
    xi2 = min(x2, x2b)
    yi2 = min(y2, y2b)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

    # Compute IoU for physical overlap (interaction)
    union_area = area1 + area2 - inter_area
    iou_val = inter_area / union_area if union_area > 0 else 0
    if iou_val > 0.05:
        return "interacting_with"

    # Check containment
    if inter_area / area1 > 0.85:
        return "inside_of"
    if inter_area / area2 > 0.85:
        return "contains"

    cx1, cy1 = (x1 + x2) / 2, (y1 + y2) / 2
    cx2, cy2 = (x1b + x2b) / 2, (y1b + y2b) / 2

    # dx/dy: positive if bbox1 (subject) is right/down relative to bbox2 (object)
    dx = cx1 - cx2
    dy = cy1 - cy2

    if abs(dx) > abs(dy):
        return "right_of" if dx > 0 else "left_of"
    else:
        if camera_angle == "behind":
            # Interpret lower on screen as "ahead_of"
            return "ahead_of" if dy > 0 else "behind"
        else:
            # Check for significant horizontal overlap for stacking
            horizontal_overlap = max(0, min(x2, x2b) - max(x1, x1b))
            min_width = min(x2 - x1, x2b - x1b)
            if min_width > 0 and horizontal_overlap / min_width > 0.5:
                return "below" if dy > 0 else "on_top_of"
            else:
                return "below" if dy > 0 else "above"


def infer_motion(prev_bbox, curr_bbox):
    x1_prev, y1_prev, x2_prev, y2_prev = prev_bbox
    x1_curr, y1_curr, x2_curr, y2_curr = curr_bbox

    w = x2_curr - x1_curr
    h = y2_curr - y1_curr
    # Ignore minor tracking jitter by requiring at least 15% of the object's larger dimension
    threshold = max(12.0, max(w, h) * 0.15)

    cx_prev = (x1_prev + x2_prev) / 2
    cy_prev = (y1_prev + y2_prev) / 2
    cx_curr = (x1_curr + x2_curr) / 2
    cy_curr = (y1_curr + y2_curr) / 2

    dx = cx_curr - cx_prev
    dy = cy_curr - cy_prev

    if abs(dx) < threshold and abs(dy) < threshold:
        return "stationary"
    elif abs(dx) > abs(dy):
        return "moving_right" if dx > 0 else "moving_left"
    else:
        return "moving_down" if dy > 0 else "moving_up"


# ---------------------------------------
# Main: Build STSG from Video with Triplets
# ---------------------------------------
# ---------------------------------------
# Main: Build STSG from Video with Triplets
# ---------------------------------------
def process_video(video_path):
    frames = extract_frames(video_path, skip=5)
    scene_graphs = []

    last_tracked_objects = []
    object_id_counter = 0

    for frame_idx, frame in frames:
        scene = SceneGraph(frame_idx)
        
        # YOLOv8 native tracking
        results = model.track(source=frame, conf=0.5, persist=True, verbose=False)
        boxes = results[0].boxes
        current_tracked_objects = []

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.int().cpu().tolist()
            cls = boxes.cls.int().cpu().tolist()
            track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)

            for idx, box in enumerate(xyxy):
                label = model.names[cls[idx]]
                bbox = tuple(box)
                t_id = track_ids[idx]
                
                if t_id is None:
                    obj_id = f"O{object_id_counter}"
                    object_id_counter += 1
                else:
                    obj_id = f"O{t_id}"

                tracked_obj = SceneObject(obj_id=obj_id, label=label, bbox=bbox)

                # Check for motion relative to last_tracked_objects
                prev_obj = next((o for o in last_tracked_objects if o.obj_id == obj_id), None)
                if prev_obj is not None:
                    motion = infer_motion(prev_obj.bbox, bbox)
                    scene.add_triplet(Triplet(subject=tracked_obj, predicate=motion, obj=None))

                current_tracked_objects.append(tracked_obj)
                scene.add_object(tracked_obj)

        # Generate spatial triplets for current frame with proximity filtering
        height, width = frame.shape[:2]
        proximity_threshold = max(width, height) * 0.45  # 45% of maximum frame dimension

        for i in range(len(current_tracked_objects)):
            for j in range(i + 1, len(current_tracked_objects)):
                obj1 = current_tracked_objects[i]
                obj2 = current_tracked_objects[j]
                
                # Proximity check
                dist = calculate_distance(obj1.bbox, obj2.bbox)
                if dist <= proximity_threshold:
                    predicate = infer_relation(obj1.bbox, obj2.bbox)
                    triplet = Triplet(subject=obj1, predicate=predicate, obj=obj2)
                    scene.add_triplet(triplet)

        last_tracked_objects = current_tracked_objects
        show_frame_with_boxes(frame, current_tracked_objects)
        scene_graphs.append(scene)

    return scene_graphs


# ---------------------------------------
# Run It
# ---------------------------------------
# 1. Define export_graphs first
def export_graphs(graphs, out_file="stsg_output.json"):
    export_data = []
    for graph in graphs:
        frame_data = {
            "frame": graph.frame_number,
            "triplets": [
                {
                    "subject": f"{triplet.subject.label} ({triplet.subject.obj_id})",
                    "predicate": triplet.predicate,
                    "object": f"{triplet.obj.label} ({triplet.obj.obj_id})" if triplet.obj else None
                }
                for triplet in graph.triplets
            ]
        }
        export_data.append(frame_data)

    with open(out_file, "w") as f:
        json.dump(export_data, f, indent=2)

    print(f"✅ Exported {len(graphs)} graphs to {out_file}")


# 2. Then call it inside main
if __name__ == "__main__":
    video_path = "DogOwner.mp4"
    graphs = process_video(video_path)

    for graph in graphs[:3]:
        print(f"\n{graph}")
        for obj in graph.objects:
            print(f"  {obj.obj_id}: {obj.label} - {obj.bbox}")
        for triplet in graph.triplets:
            sub_str = f"{triplet.subject.label} ({triplet.subject.obj_id})"
            if triplet.obj is None:
                print(f"  Motion Triplet: ({sub_str}, {triplet.predicate})")
            else:
                obj_str = f"{triplet.obj.label} ({triplet.obj.obj_id})"
                print(f"  Spatial Triplet: ({sub_str}, {triplet.predicate}, {obj_str})")

    export_graphs(graphs)
