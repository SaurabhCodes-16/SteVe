"""LoRA fine-tune Qwen2.5-1.5B-Instruct to answer STAR questions from scene graphs.

Loss is computed only on the answer letter (prompt tokens are masked), so the model
learns to map graph + question -> option. Fits a 6 GB GPU: bf16 weights, gradient
checkpointing, batch 1 with gradient accumulation.

Usage: python train_lora.py --epochs 1
"""
import argparse, math, random, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from common import MODEL_ID, read_jsonl, encode_prompt

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--out", default=str(HERE / "lora_star"))
    a = ap.parse_args()
    torch.manual_seed(0); random.seed(0)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    eos = tok.convert_tokens_to_ids("<|im_end|>")
    data = []
    for r in read_jsonl(HERE / "data" / "train.jsonl"):
        p = encode_prompt(tok, r["prompt"])
        ans = tok.encode(r["answer"], add_special_tokens=False) + [eos]
        data.append((p + ans, [-100] * len(p) + ans))

    steps = math.ceil(len(data) * a.epochs / a.accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    model.train()
    order = []
    while len(order) < steps * a.accum:
        order += random.sample(range(len(data)), len(data))
    order = order[:steps * a.accum]

    t0, run, n_run = time.time(), 0.0, 0
    for i, idx in enumerate(order):
        ids, labels = data[idx]
        loss = model(input_ids=torch.tensor([ids]).cuda(), labels=torch.tensor([labels]).cuda()).loss
        (loss / a.accum).backward()
        run += loss.item(); n_run += 1
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            s = (i + 1) // a.accum
            if s % 10 == 0 or s == steps:
                el = time.time() - t0
                print(f"step {s}/{steps} loss {run / n_run:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} | {el/60:.1f} min, eta {el/s*(steps-s)/60:.1f} min "
                      f"| peak mem {torch.cuda.max_memory_allocated()/2**30:.2f} GB", flush=True)
                run, n_run = 0.0, 0
    model.save_pretrained(a.out)
    print("saved adapter to", a.out)


if __name__ == "__main__":
    main()
