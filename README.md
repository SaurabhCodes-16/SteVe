# SteVe: Spatio-Temporal Scene Graphs & Video LLM Reasoning

SteVe is an experimental framework that leverages **Spatio-Temporal Scene Graphs (STSG)** and **Large Language Models (LLMs)** to perform visual reasoning and answer natural language questions about video content.

By translating video frames into semantic scene graphs (consisting of objects, spatial relationships, and motion predicates), SteVe abstracts visual data into structured text that local LLMs can query and reason over with high accuracy.

---

## 🚀 Features

* **Object Detection & Tracking:** Uses YOLOv8 (`yolov8n.pt`) to detect objects (e.g., cats, dogs, persons) and tracks their identities across frames using IoU (Intersection over Union).
* **Spatial Relationship Inference:** Automatically infers 2D spatial layouts (`ahead_of`, `behind`, `left_of`, `right_of`, `above`, `below`) based on bounding box coordinates.
* **Motion Predicate Inference:** Determines the velocity and direction of object movements (`moving_left`, `moving_right`, `moving_up`, `moving_down`, `stationary`) by tracking bounding box centers across frames.
* **Tracklet Filtering:** Isolates specific timelines (tracklets) related to query objects, preventing context window bloat in LLM queries.
* **5-Step Value of Tracking (VoT) Pipeline:**
  1. **Target Identification:** Parses the user's natural language question to extract target entities.
  2. **Tracklet Extraction:** Queries the STSG database for frames containing those targets.
  3. **Action Analysis:** Summarizes events and movements purely from graph data.
  4. **QA via Ranking:** Scores multiple-choice options or generates open-ended answers.
  5. **Verification:** Self-corrects and verifies if answers align with facts and commonsense.

---

## 📂 Repository Structure

```
SteVe/
├── STSG/                    # Spatio-Temporal Scene Graph Generator
│   ├── stsg.py              # Main scene-graph extraction logic
│   ├── stsg_output.json     # Generated scene graph database (JSON)
│   ├── yolov8n.pt           # Pretrained YOLOv8 weights
│   └── *.mp4                # Source video assets (Cat, Yoga, etc.)
└── LLM/                     # LLM Reasoning Engine
    └── vot.py               # 5-Step QA reasoning pipeline
```

---

## 🛠️ Installation & Setup

### 1. Python Environment Setup
Install the necessary computer vision, deep learning, and network libraries:
```bash
pip install opencv-python ultralytics requests matplotlib numpy
```

### 2. LLM Backend Setup (Ollama)
SteVe uses a local Ollama instance running the **Mistral** model for offline, private reasoning.
1. Download and run the **[Ollama installer](https://ollama.com/download)** for your operating system.
2. Open your terminal and pull the Mistral model:
   ```bash
   ollama run mistral
   ```

---

## 🚦 How to Run the Pipeline

### Step 1: Generate the Spatio-Temporal Scene Graph
Process your video files into structured spatial-temporal graphs. By default, it processes `cat2.mp4`:
```bash
cd STSG
python stsg.py
```
This script will:
1. Load YOLOv8 and run inference on the video.
2. Render a visualization window showing detected objects.
3. Save the scene graph output structure into [STSG/stsg_output.json](STSG/stsg_output.json).

### Step 2: Run LLM Question Answering (VoT)
Ask natural language questions about the video contents based purely on the generated scene graph:
```bash
cd ../LLM
python vot.py
```
**Example Interaction:**
```
📂 Loaded 58 frames from STSG.
❓ Enter your question about the video: What is the cat doing?
📘 Do you have multiple options? (y/n): n

🔍 Step 1: Identifying targets...
→ Targets: ['cat']

📌 Step 2: Extracting relevant tracklets...
🎥 Step 3: Analyzing actions...
✅ Step 5: Verifying answer...

=== ANSWER ===
The cat is moving left, then moves downwards, and eventually moves upwards and to the right, showing active locomotion across the scene.
```

---

## 🧠 Technical Details

### Scene Graph Schema
The generated [stsg_output.json](STSG/stsg_output.json) records each frame's dynamic relationships:
```json
[
  {
    "frame": 5,
    "triplets": [
      {
        "subject": "cat",
        "predicate": "moving_left",
        "object": null
      }
    ]
  },
  {
    "frame": 25,
    "triplets": [
      {
        "subject": "cat",
        "predicate": "below",
        "object": "table"
      }
    ]
  }
]
```

### Inferred Predicates
* **Spatial Relations:** Calculated relative to object centers and bounding box dimensions. 
* **Motion Predicates:** Uses a minimum threshold of 5 pixels displacement to distinguish actual movement from frame noise.
