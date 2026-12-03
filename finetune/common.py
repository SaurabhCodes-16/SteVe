import json
import torch

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LEN = 1536
LETTERS = "ABCD"
SYSTEM = "You answer questions about videos using their scene graphs."


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def encode_prompt(tok, prompt):
    """Chat-formatted prompt ids, left-truncated (oldest keyframes dropped) to fit MAX_LEN-1."""
    text = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > MAX_LEN - 1:
        ids = ids[:16] + ids[-(MAX_LEN - 1 - 16):]  # keep chat header + the end (question)
    return ids


def letter_ids(tok):
    return [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]


@torch.no_grad()
def predict(model, tok, prompt):
    """Pick the option letter with the highest next-token logit (no free-form generation)."""
    ids = torch.tensor([encode_prompt(tok, prompt)], device=model.device)
    logits = model(input_ids=ids).logits[0, -1]
    return LETTERS[int(logits[letter_ids(tok)].argmax())]
