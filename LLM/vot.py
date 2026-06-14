import json
import requests
import re

# ---------------------------- Config ---------------------------- #
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"
STSG_PATH = "../STSG/stsg_output.json"

# ---------------------------- Utils ---------------------------- #
def load_stsg(filepath=STSG_PATH):
    with open(filepath, "r") as f:
        return json.load(f)

stsg_data = load_stsg()
print(f"📂 Loaded {len(stsg_data)} frames from STSG.")
print(f"🧪 Sample triplets from first frame with data:")
for f in stsg_data:
    if f["triplets"]:
        print(json.dumps(f, indent=2))
        break

def call_ollama(prompt, model=OLLAMA_MODEL):
    try:
        response = requests.post(OLLAMA_URL, json={
            "model": model,
            "prompt": prompt,
            "stream": False
        })
        response.raise_for_status()
        result = response.json()
        return result.get("response", "⚠️ No valid response.")
    except requests.exceptions.RequestException as e:
        return f"❌ Connection error: {e}"

# ------------------------ VoT Step 1: Target Identification ------------------------ #
def identify_targets(question):
    prompt = f"""You are a reasoning assistant.
Given this question, identify the key object(s) involved or referred to.
Return ONLY a JSON list of object names, like ["cat", "dog"].
Do NOT return any other structure.

Question: "{question}"
"""
    response = call_ollama(prompt)

    # Try parsing the response
    try:
        parsed = json.loads(response)

        # Handle case where response is {"objects": [...]}
        if isinstance(parsed, dict) and "objects" in parsed:
            targets = parsed["objects"]
        elif isinstance(parsed, list):
            targets = parsed
        else:
            raise ValueError("Unexpected JSON structure.")

    except Exception as e:
        print(f"⚠️ Failed to parse response: {e}")
        parsed = response
        targets = re.findall(r'"(.*?)"', response)

    targets = [t.lower().strip() for t in targets if t]
    return targets, parsed

# ------------------------ VoT Step 2: STSG Tracklets ------------------------ #
def match_target(target, text):
    target = target.lower().strip()
    text = text.lower().strip()
    if not target or not text:
        return False
    if target in text:
        return True
    t_stem = target.rstrip('s')
    text_label = text.split('(')[0].strip().rstrip('s')
    if t_stem and text_label and (t_stem == text_label or t_stem in text_label or text_label in t_stem):
        return True
    return False

def extract_tracklets(stsg_data, targets):
    tracklets = []
    for frame in stsg_data:
        relevant = [
            t for t in frame.get("triplets", [])
            if any(
                match_target(target, t.get("subject") or "") or
                match_target(target, t.get("object") or "")
                for target in targets
            )
        ]
        if relevant:
            tracklets.append({
                "frame": frame.get("frame", "unknown"),
                "triplets": relevant
            })
    return tracklets

def format_tracklets(tracklets):
    text = ""
    for frame in tracklets:
        text += f"Frame {frame['frame']}:\n"
        for triplet in frame["triplets"]:
            text += f"  - {triplet['subject']} {triplet['predicate']} {triplet['object']}\n"
        text += "\n"
    return text

# ------------------------ VoT Step 3: Action Analysis ------------------------ #
def analyze_actions(tracklet_text, targets):
    target_str = ", ".join(targets)
    prompt = f"""You are a Visual Reasoning Assistant.

Here is a list of events involving the following object(s): {target_str}

(These events come directly from a scene graph extracted from a video.)

Summarize the behavior and actions of the target(s) based on the scene graph. Note any physical interactions (e.g., overlapping or contact represented by "interacting_with") and movement patterns (e.g. moving towards each other, changing directions).

Scene Graph:
{tracklet_text}

Q: What is happening in the video? What can be concluded based on this data?
A:"""
    return call_ollama(prompt)

# ------------------------ VoT Step 4: QA via Ranking ------------------------ #
def answer_question_with_ranking(question, observations, options):
    opt_text = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])
    prompt = f"""You are a QA Ranker.
Based on the following observations:
{observations}

Answer the question: "{question}"

You MUST choose from the following options:
{opt_text}

For each option, explain if the physical observations support it, then score it from 1 to 10.

Use the following semantic guidelines:
- "sitting" or "standing still" means objects are mostly stationary across the entire video (represented by "stationary" predicates and no significant locomotion).
- "walking parallel" means objects move in the same direction at the same time without intersecting or overlapping (no "interacting_with").
- "fighting" (or play-fighting) is characterized by objects physically overlapping ("interacting_with") and moving dynamically/erratically in opposite, changing, or colliding directions. For animals (like dogs or cats), physical overlap ("interacting_with") coupled with continuous movement is a direct indicator of fighting/playing.

Choose the option that describes the dominant active event across the video. Do NOT choose "sitting" or "standing still" if the objects are active and interacting for the majority of the video.
Ensure you ONLY score the options provided above. Do NOT invent new options.

At the very end of your response, write:
FINAL_ANSWER: <Option Letter>"""
    return call_ollama(prompt)

# ------------------------ VoT Step 5: Answer Verification ------------------------ #
def verify_answer(answer, question, observations):
    prompt = f"""We predicted the answer: "{answer}"
Based on this question: "{question}"
And these observations:\n{observations}

1. Does the answer match what is happening in the scene?
2. Does it contradict commonsense?

Provide a short verification and say if it is VALID or NOT VALID."""
    return call_ollama(prompt)

# ------------------------ VoT Pipeline ------------------------ #
def vot_pipeline(question, stsg_data, options=None):
    print("🔍 Step 1: Identifying targets...")
    targets, target_text = identify_targets(question)
    print("→ Targets:", targets)

    print("\n📌 Step 2: Extracting relevant tracklets...")
    tracklets = extract_tracklets(stsg_data, targets)

    if not tracklets:
        print("⚠️ No relevant scene graph information found for the targets.")
        return {
            "targets": ", ".join(targets),
            "tracklets": "None found.",
            "observations": "No relevant data to analyze.",
            "answer": "N/A",
            "verification": "N/A"
        }

    tracklet_text = format_tracklets(tracklets)

    print("\n🎥 Step 3: Analyzing actions...")
    action_obs = analyze_actions(tracklet_text, targets)

    if options:
        print("\n🧠 Step 4: Answering via ranking...")
        result = answer_question_with_ranking(question, action_obs, options)
    else:
        result = call_ollama(f"Answer the question based on:\n{action_obs}\nQuestion: {question}")

    print("\n✅ Step 5: Verifying answer...")
    
    # Try parsing FINAL_ANSWER from the ranking output
    match = re.search(r'FINAL_ANSWER:\s*([A-D])', result)
    if match and options:
        opt_idx = ord(match.group(1)) - 65
        if 0 <= opt_idx < len(options):
            final_answer = f"{match.group(1)}. {options[opt_idx]}"
        else:
            final_answer = match.group(1)
    else:
        # Fallback to the original line splitting
        lines = [line.strip() for line in result.strip().splitlines() if line.strip()]
        final_answer = lines[-1].strip("[](). ") if lines else "N/A"
        
    verification = verify_answer(final_answer, question, action_obs)

    return {
        "targets": ", ".join(targets),
        "tracklets": tracklet_text.strip(),
        "observations": action_obs.strip(),
        "answer": result.strip(),
        "verification": verification.strip()
    }

# ------------------------ CLI ------------------------ #
if __name__ == "__main__":
    stsg_data = load_stsg()
    question = input("❓ Enter your question about the video: ")

    choice = input("📘 Do you have multiple options? (y/n): ")
    options = None
    if choice.lower() == 'y':
        options = []
        print("👉 Enter one option per line (leave blank to end):")
        while True:
            opt = input(f"Option {chr(65 + len(options))}: ")
            if not opt.strip():
                break
            options.append(opt.strip())

    result = vot_pipeline(question, stsg_data, options)

    print("\n🧠 Final Output:")
    for key, value in result.items():
        if isinstance(value, (dict, list)):
            print(f"\n=== {key.upper()} ===\n{json.dumps(value, indent=2)}")
        else:
            print(f"\n=== {key.upper()} ===\n{value}")
