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
def show_frame_with_boxes(frame, detections, scale=0.5):
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = det["label"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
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

# ---------------------------------------
# Simple Relation Inference Logic
# ---------------------------------------
def infer_relation(bbox1, bbox2, camera_angle="behind"):
    x1, y1, x2, y2 = bbox1
    x1b, y1b, x2b, y2b = bbox2

    cx1, cy1 = (x1 + x2) / 2, (y1 + y2) / 2
    cx2, cy2 = (x1b + x2b) / 2, (y1b + y2b) / 2

    dx, dy = cx2 - cx1, cy2 - cy1

    if camera_angle == "behind":
        # Interpret "below" as "ahead"
        if abs(dy) > abs(dx):
            return "ahead_of" if dy > 0 else "behind"
        else:
            return "right_of" if dx > 0 else "left_of"
    else:
        # Default spatial logic
        if abs(dx) > abs(dy):
            return "right_of" if dx > 0 else "left_of"
        else:
            return "below" if dy > 0 else "above"


def infer_motion(prev_bbox, curr_bbox):
    x1_prev, y1_prev, x2_prev, y2_prev = prev_bbox
    x1_curr, y1_curr, x2_curr, y2_curr = curr_bbox

    cx_prev = (x1_prev + x2_prev) / 2
    cy_prev = (y1_prev + y2_prev) / 2
    cx_curr = (x1_curr + x2_curr) / 2
    cy_curr = (y1_curr + y2_curr) / 2

    dx = cx_curr - cx_prev
    dy = cy_curr - cy_prev

    if abs(dx) < 5 and abs(dy) < 5:
        return "stationary"
    elif abs(dx) > abs(dy):
        return "moving_right" if dx > 0 else "moving_left"
    else:
        return "moving_down" if dy > 0 else "moving_up"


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
        detections = detect_objects(frame)
        current_tracked_objects = []

        for det in detections:
            matched = False
            label = det["label"]
            bbox = det["bbox"]

            for prev_obj in last_tracked_objects:
                if label == prev_obj.label and iou(bbox, prev_obj.bbox) > 0.5:
                    tracked_obj = SceneObject(obj_id=prev_obj.obj_id, label=label, bbox=bbox)
                    
                    # Motion inference
                    motion = infer_motion(prev_obj.bbox, bbox)
                    if motion != "stationary":
                        scene.add_triplet(Triplet(subject=tracked_obj, predicate=motion, obj=None))
                    
                    matched = True
                    break

            if not matched:
                tracked_obj = SceneObject(obj_id=f"O{object_id_counter}", label=label, bbox=bbox)
                object_id_counter += 1

            current_tracked_objects.append(tracked_obj)
            scene.add_object(tracked_obj)

        # Generate spatial triplets for current frame
        for i in range(len(current_tracked_objects)):
            for j in range(i + 1, len(current_tracked_objects)):
                obj1 = current_tracked_objects[i]
                obj2 = current_tracked_objects[j]
                predicate = infer_relation(obj1.bbox, obj2.bbox)
                triplet = Triplet(subject=obj1, predicate=predicate, obj=obj2)
                scene.add_triplet(triplet)

        last_tracked_objects = current_tracked_objects
        show_frame_with_boxes(frame, detections)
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
                    "subject": triplet.subject.label,
                    "predicate": triplet.predicate,
                    "object": triplet.obj.label if triplet.obj else None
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
    video_path = "cat2.mp4"
    graphs = process_video(video_path)

    for graph in graphs[:3]:
        print(f"\n{graph}")
        for obj in graph.objects:
            print(f"  {obj.obj_id}: {obj.label} - {obj.bbox}")
        for triplet in graph.triplets:
            if triplet.obj is None:
                print(f"  Motion Triplet: ({triplet.subject.label}, {triplet.predicate})")
            else:
                print(f"  Spatial Triplet: ({triplet.subject.label}, {triplet.predicate}, {triplet.obj.label})")

    export_graphs(graphs)
