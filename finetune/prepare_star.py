"""Turn STAR QA + ground-truth situation graphs into SteVe-style scene-graph prompts.

Each example: per-keyframe triplets (subject predicate object), then the
question and 4 options. Target = option letter. Consecutive identical keyframes are
merged so long clips fit in the context window.

Action labels are dropped by default: STAR generates its questions from them, so
including them lets a model copy the answer (zero-shot Qwen-1.5B hit 95.6%).

Usage: python prepare_star.py --n_train 6000 --n_val 1000
"""
import argparse, json, random
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "star"
OUT = Path(__file__).resolve().parent / "data"
LETTERS = "ABCD"


def load_classes(name):
    m = {}
    for line in open(DATA / "classes" / f"{name}_classes.txt", encoding="utf-8"):
        line = line.strip()
        if line:
            k, v = line.split(" ", 1)
            m[k] = v
    return m


OBJ, REL, ACT = load_classes("object"), load_classes("relationship"), load_classes("action")


def frame_text(sit, with_actions=False):
    trips = sorted({f"{OBJ.get(s, s)} {REL.get(r, r)} {OBJ.get(o, o)}"
                    for (s, o), r in zip(sit.get("rel_pairs", []), sit.get("rel_labels", []))})
    acts = sorted({ACT.get(a, a) for a in sit.get("actions", [])})
    parts = []
    if trips:
        parts.append("; ".join(trips))
    if acts and with_actions:
        parts.append("actions: " + ", ".join(acts))
    return " | ".join(parts)


def graph_text(situations, max_lines=24, with_actions=False):
    lines, prev = [], None
    for fid in sorted(situations, key=int):
        t = frame_text(situations[fid], with_actions)
        if t and t != prev:  # merge identical consecutive keyframes
            lines.append(f"[{int(fid)}] {t}")
            prev = t
    if len(lines) > max_lines:  # uniform temporal subsample, keep first/last
        idx = [round(i * (len(lines) - 1) / (max_lines - 1)) for i in range(max_lines)]
        lines = [lines[i] for i in idx]
    return "\n".join(lines)


def build_prompt(q, with_actions=False):
    opts = "\n".join(f"{LETTERS[c['choice_id']]}. {c['choice']}" for c in q["choices"])
    return ("Below is a spatio-temporal scene graph of a video: one line per keyframe, "
            "with (subject predicate object) relations"
            + (" and the actions happening" if with_actions else "") + ".\n\n"
            f"Scene graph:\n{graph_text(q['situations'], with_actions=with_actions)}\n\n"
            f"Question: {q['question']}\nOptions:\n{opts}\n"
            "Answer with the letter of the correct option.")


def convert(q, with_actions=False):
    ans = next(c["choice_id"] for c in q["choices"] if c["choice"] == q["answer"])
    return {"id": q["question_id"], "type": q["question_id"].split("_")[0],
            "prompt": build_prompt(q, with_actions), "answer": LETTERS[ans]}


def stratified(items, n, seed):
    """Sample n items with an equal share per question type (Interaction/Sequence/...)."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for x in items:
        by[x["question_id"].split("_")[0]].append(x)
    per = n // len(by)
    out = []
    for k in sorted(by):
        rng.shuffle(by[k])
        out += by[k][:per]
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=6000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with_actions", action="store_true",
                    help="include GT action labels (leaks the answer: STAR questions are generated from them)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for split, n in [("train", a.n_train), ("val", a.n_val)]:
        raw = json.load(open(DATA / f"STAR_{split}.json", encoding="utf-8"))
        rows = [convert(q, a.with_actions) for q in stratified(raw, n, a.seed)]
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        lens = sorted(len(r["prompt"]) for r in rows)
        print(f"{split}: {len(rows)} examples | types {dict(Counter(r['type'] for r in rows))}")
        print(f"  answer letters {dict(sorted(Counter(r['answer'] for r in rows).items()))}"
              f" | prompt chars median {lens[len(lens)//2]}, p95 {lens[int(.95*len(lens))]}")
    print("\nExample prompt:\n" + rows[0]["prompt"] + f"\n-> {rows[0]['answer']}")


if __name__ == "__main__":
    main()
