"""Accuracy on the STAR val subset, overall and per question type.

  python eval_star.py                      # zero-shot Qwen2.5-1.5B (baseline)
  python eval_star.py --adapter lora_star  # LoRA fine-tuned
  python eval_star.py --ollama mistral --n 200   # prompted Mistral-7B (the original SteVe LLM)
"""
import argparse, json, re
from collections import defaultdict
from pathlib import Path
from common import MODEL_ID, read_jsonl, predict, LETTERS

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter")
    ap.add_argument("--ollama")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    rows = read_jsonl(HERE / "data" / "val.jsonl")[:a.n]

    if a.ollama:
        import requests
        def pred(p):
            r = requests.post("http://localhost:11434/api/generate", json={
                "model": a.ollama, "stream": False, "options": {"temperature": 0, "num_ctx": 4096},
                "prompt": p + "\nReply with only the letter."}).json()["response"]
            m = re.search(r"\b([ABCD])\b", r)
            return m.group(1) if m else "?"
        name = f"ollama:{a.ollama}"
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).cuda().eval()
        if a.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, HERE / a.adapter).eval()
        pred = lambda p: predict(model, tok, p)
        name = f"{MODEL_ID}" + (f" + {a.adapter}" if a.adapter else " (zero-shot)")

    hit, tot = defaultdict(int), defaultdict(int)
    for i, r in enumerate(rows, 1):
        ok = pred(r["prompt"]) == r["answer"]
        for k in (r["type"], "Overall"):
            hit[k] += ok; tot[k] += 1
        if i % 100 == 0:
            print(f"{i}/{len(rows)} running acc {hit['Overall']/tot['Overall']:.3f}", flush=True)

    res = {k: round(100 * hit[k] / tot[k], 1) for k in sorted(tot)}
    print(f"\n{name} on {len(rows)} STAR val questions:\n" + json.dumps(res, indent=2))
    with open(HERE / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"model": name, "n": len(rows), **res}) + "\n")


if __name__ == "__main__":
    main()
