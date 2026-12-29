# SteVe: Spatio-Temporal Scene Graphs & Video LLM Reasoning

SteVe is an experimental framework that leverages **Spatio-Temporal Scene Graphs (STSG)** and **Large Language Models (LLMs)** to perform visual reasoning and answer natural language questions about video content.

By translating video frames into semantic scene graphs (consisting of objects, spatial relationships, and motion predicates), SteVe abstracts visual data into structured text that local LLMs can query and reason over with high accuracy.

---

## 🚀 Features

* **Object Detection & Tracking:** Uses YOLOv8 (`yolov8n.pt`) with its native `ByteTrack` / `BoT-SORT` tracking state machine to maintain persistent object identities (`dog (O1)`, `dog (O2)`) across frames.
* **Spatial Relationship Inference:** Automatically infers 2D spatial layouts (`left_of`, `right_of`, `above`, `below`, `on_top_of`, `inside_of`, `contains`) and checks for physical overlap (**`interacting_with`** when IoU $\ge 0.05$).
* **Motion Predicate Inference:** Tracks velocity and displacement relative to the object's dimensions (`max(12, max(w, h) * 0.15)`) to filter out detector/camera jitter. Explicitly records directional movement (`moving_left`, `moving_right`, `moving_up`, `moving_down`) and idle states (`stationary`).
* **Robust Target Extraction:** Downstream pipeline automatically matches singular and plural query targets (e.g. matching target "dogs" to graph nodes "dog (O1)").
* **5-Step Value of Tracking (VoT) Pipeline:**
  1. **Target Identification:** Parses the user's natural language question to extract target entities.
  2. **Tracklet Extraction:** Queries the STSG database for frames containing those targets (supporting plural/singular normalization).
  3. **Action Analysis:** Summarizes events and movements purely from graph data.
  4. **QA via Ranking:** Scores multiple-choice options or generates open-ended answers using structured mapping guidelines (e.g., mapping close overlap and crossing paths to "fighting"). Enforces a dedicated `FINAL_ANSWER` tag output.
  5. **Verification:** Self-corrects and verifies if the parsed answer aligns with observations and commonsense.

---

## 📂 Repository Structure

```
SteVe/
├── STSG/                    # Spatio-Temporal Scene Graph Generator
│   ├── stsg.py              # Main scene-graph extraction logic
│   ├── stsg_output.json     # Generated scene graph database (JSON)
│   ├── yolov8n.pt           # Pretrained YOLOv8 weights
│   └── *.mp4                # Source video assets (Cat, Yoga, etc.)
├── LLM/                     # LLM Reasoning Engine
│   └── vot.py               # 5-Step QA reasoning pipeline
└── finetune/                # LoRA fine-tuning on the STAR benchmark
    ├── prepare_star.py      # Builds the train/val files from STAR
    ├── train_lora.py        # LoRA training
    └── eval_star.py         # Zero-shot and LoRA evaluation
```

---

## 🛠️ Installation & Setup

### 1. Python Environment Setup
Install the necessary computer vision, deep learning, and network libraries:
```bash
pip install opencv-python ultralytics requests matplotlib numpy
```
Fine-tuning (`finetune/`) also needs:
```bash
pip install torch transformers peft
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
Process your video files into structured spatial-temporal graphs. Configure the video path in the main block of [STSG/stsg.py](STSG/stsg.py) and run:
```bash
cd STSG
python stsg.py
```
This script will:
1. Load YOLOv8 and run tracking on the video.
2. Render a visualization window showing detected objects labeled with their tracking IDs.
3. Save the scene graph output structure into [STSG/stsg_output.json](STSG/stsg_output.json).

### Step 2: Run LLM Question Answering (VoT)
Ask natural language questions about the video contents based purely on the generated scene graph:
```bash
cd ../LLM
python vot.py
```
**Example Interaction:**
```
📂 Loaded 35 frames from STSG.
❓ Enter your question about the video: what are the dogs doing?
📘 Do you have multiple options? (y/n): y
👉 Enter one option per line (leave blank to end):
Option A: are they walking parallel?
Option B: are they fighting?
Option C: are they standing still?

🔍 Step 1: Identifying targets...
→ Targets: ['dogs']

📌 Step 2: Extracting relevant tracklets...
🎥 Step 3: Analyzing actions...
🧠 Step 4: Answering via ranking...
✅ Step 5: Verifying answer...

=== ANSWER ===
FINAL_ANSWER: B. are they fighting? (Score: 9)
```

---

## 🧠 Technical Details

### Scene Graph Schema
The generated [stsg_output.json](STSG/stsg_output.json) records each frame's dynamic relationships including tracking IDs:
```json
[
  {
    "frame": 5,
    "triplets": [
      {
        "subject": "dog (O1)",
        "predicate": "stationary",
        "object": null
      }
    ]
  },
  {
    "frame": 60,
    "triplets": [
      {
        "subject": "dog (O1)",
        "predicate": "interacting_with",
        "object": "dog (O2)"
      }
    ]
  }
]
```

### Fine-tuning on STAR (scene graph → answer)
`finetune/` LoRA fine-tunes **Qwen2.5-1.5B-Instruct** to answer multiple-choice video questions from spatio-temporal scene graphs, using the [STAR benchmark](https://bobbywu.com/STAR/) and its ground-truth situation graphs.

| STAR val (1,000 Qs, balanced) | Overall | Interaction | Sequence | Prediction | Feasibility |
|---|---|---|---|---|---|
| Zero-shot Qwen2.5-1.5B | 69.6 | 63.2 | 69.2 | 74.4 | 71.6 |
| + LoRA (6K train Qs, 1 epoch) | **81.6** | 71.2 | 84.0 | 86.0 | 85.2 |

* **Input:** per-keyframe `(subject predicate object)` relations; identical consecutive keyframes merged, at most 24 lines.
* **Leakage fix:** STAR's graphs also carry action labels, and STAR generates its questions from them. With actions included, zero-shot accuracy was already 95.6%, so they are dropped and the model must infer actions from relations (`--with_actions` restores them).
* **Training:** LoRA r=16 on all attention/MLP projections (18.5M trainable params), loss on the answer letter only, bf16 + gradient checkpointing, batch 1 × 16 accumulation, lr 2e-4 cosine. Took 117 min on an RTX 4050 Laptop GPU (6 GB) with 5.9 GB peak memory.
* **Eval:** argmax over the logits of `A`–`D` (no free-form generation).
* **Caveats:** ground-truth graphs, not SteVe's YOLO graphs; a single seed; a val subset.

```bash
# download STAR_train.json, STAR_val.json and classes.zip (unzipped) into data/star/
cd finetune
python prepare_star.py            # -> data/train.jsonl, data/val.jsonl
python eval_star.py               # zero-shot baseline
python train_lora.py              # -> lora_star/
python eval_star.py --adapter lora_star
```

### Inferred Predicates
* **Spatial Relations:** Calculated relative to object centers and bounding box dimensions. If boxes intersect with an IoU $\ge 0.05$, relation becomes `interacting_with`. Stacking is identified as `on_top_of` / `below`.
* **Motion Predicates:** Uses a size-relative adaptive displacement threshold (`max(12, max(w, h) * 0.15)`) to filter out minor tracking/detection jitter, explicitly recording active directions and `stationary` states.
