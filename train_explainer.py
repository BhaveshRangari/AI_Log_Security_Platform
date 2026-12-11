"""
train_explainer.py  -  QLoRA fine-tuning of the explanation model.

Run from the project root (venv_llm active):
    python train_explainer.py --dry-run      # checks data + token lengths, no GPU used
    python train_explainer.py                # real training

Reads : data\\explain\\sft_train.jsonl, sft_dev.jsonl   (made by validate_explanations.py)
Writes: models\\explainer_lora\\   (best adapter, chosen by dev loss)
        reports\\train_log.csv    (loss per epoch)

Plain PyTorch loop on purpose (no trl): fewer version problems on Windows.
Loss is computed only on the assistant answer, never on the prompt.
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_example(tok, messages, max_seq):
    """Return (input_ids, labels) or None if too long. Loss only on the answer."""
    prompt_text = tok.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
    answer_text = messages[2]["content"].strip() + "<|im_end|>\n"
    p = tok(prompt_text, add_special_tokens=False)["input_ids"]
    a = tok(answer_text, add_special_tokens=False)["input_ids"]
    if len(p) + len(a) > max_seq:
        return None
    return p + a, [-100] * len(p) + a


def make_dataset(tok, rows, max_seq, name):
    data, dropped, lens = [], 0, []
    for r in rows:
        msgs = r["messages"]
        if len(msgs) < 3 or msgs[2]["role"] != "assistant":
            dropped += 1
            continue
        ex = build_example(tok, msgs, max_seq)
        if ex is None:
            dropped += 1
            continue
        data.append(ex)
        lens.append(len(ex[0]))
    if lens:
        print("  %-5s %4d examples | tokens avg %d, max %d | dropped (too long/bad): %d"
              % (name, len(data), sum(lens) // len(lens), max(lens), dropped))
    else:
        print("  %-5s 0 examples (dropped %d)" % (name, dropped))
    return data


def to_batch(ex, device):
    import torch
    ids = torch.tensor([ex[0]], dtype=torch.long, device=device)
    lab = torch.tensor([ex[1]], dtype=torch.long, device=device)
    return ids, lab, torch.ones_like(ids)


def answer_loss(model, ids, lab, att, compute_dtype):
    """Cross-entropy on the answer tokens only. Asks the model for logits of the last
    (answer+1) positions instead of all positions: saves ~0.5 GB on a 4 GB GPU."""
    import torch
    import torch.nn.functional as F
    n_ans = int((lab != -100).sum().item())
    with torch.autocast("cuda", dtype=compute_dtype):
        out = model(input_ids=ids, attention_mask=att, logits_to_keep=n_ans + 1)
    logits = out.logits[:, :-1, :].float()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, -n_ans:].reshape(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data-dir", default="data/explain")
    ap.add_argument("--out", default="models/explainer_lora")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="use only first N train rows (quick test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="only tokenize and report, no model")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    train_path, dev_path = data_dir / "sft_train.jsonl", data_dir / "sft_dev.jsonl"
    for p in (train_path, dev_path):
        if not p.exists():
            sys.exit("Missing %s. Run validate_explanations.py first." % p)

    train_rows, dev_rows = read_jsonl(train_path), read_jsonl(dev_path)
    if args.limit:
        train_rows = train_rows[:args.limit]
    print("Rows: train %d, dev %d" % (len(train_rows), len(dev_rows)))
    if len(train_rows) < 150:
        print("WARNING: only %d training rows. The model will learn the format but stay weak."
              " Aim for 300+ (file more chunks)." % len(train_rows))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)

    print("Tokenizing (max %d tokens):" % args.max_seq)
    train = make_dataset(tok, train_rows, args.max_seq, "train")
    dev = make_dataset(tok, dev_rows, args.max_seq, "dev")
    if not train or not dev:
        sys.exit("Train or dev set is empty after filtering.")

    steps_per_epoch = math.ceil(len(train) / args.grad_accum)
    print("Optimizer steps: %d per epoch, %d total" % (steps_per_epoch, steps_per_epoch * args.epochs))
    if args.dry_run:
        print("Dry run finished. Data looks usable.")
        return

    import torch
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. Run check_gpu.py, or use Colab.")

    from transformers import (AutoModelForCausalLM, BitsAndBytesConfig,
                              get_cosine_schedule_with_warmup)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print("Loading %s in 4-bit (%s compute)..." % (args.model, "bf16" if use_bf16 else "fp16"))
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb,
                                                 device_map={"": 0}, dtype=compute_dtype)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = steps_per_epoch * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    device = torch.device("cuda")

    def dev_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for ex in dev:
                ids, lab, att = to_batch(ex, device)
                tot += answer_loss(model, ids, lab, att, compute_dtype).item()
                n += 1
        model.train()
        return tot / max(1, n)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    log_rows = []
    best = float("inf")
    skipped = 0
    rng = random.Random(args.seed)
    t0 = time.time()
    model.train()

    try:
        for epoch in range(1, args.epochs + 1):
            order = list(range(len(train)))
            rng.shuffle(order)
            run_loss, run_n, micro = 0.0, 0, 0
            opt.zero_grad(set_to_none=True)
            for i, idx in enumerate(order, 1):
                ids, lab, att = to_batch(train[idx], device)
                try:
                    loss = answer_loss(model, ids, lab, att, compute_dtype)
                    scaler.scale(loss / args.grad_accum).backward()
                    run_loss += loss.item()
                    run_n += 1
                except (torch.cuda.OutOfMemoryError, RuntimeError, torch.AcceleratorError) as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    skipped += 1
                    print("  (out of memory on one example, skipped it; %d skipped so far)" % skipped)
                    loss = out = None
                    torch.cuda.empty_cache()
                    if skipped > 25:
                        raise
                micro += 1
                if micro == args.grad_accum or i == len(order):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    micro = 0
                if i % 40 == 0 or i == len(order):
                    el = time.time() - t0
                    done = (epoch - 1) * len(train) + i
                    eta = el / done * (len(train) * args.epochs - done)
                    print("  epoch %d/%d  %4d/%d  train loss %.3f  elapsed %dm  left ~%dm"
                          % (epoch, args.epochs, i, len(train), run_loss / max(1, run_n), el // 60, eta // 60))
            dl = dev_loss()
            tl = run_loss / max(1, run_n)
            print("EPOCH %d done: train loss %.3f | dev loss %.3f | GPU peak %.1f GB"
                  % (epoch, tl, dl, torch.cuda.max_memory_allocated() / 1e9))
            log_rows.append((epoch, round(tl, 4), round(dl, 4)))
            if dl < best:
                best = dl
                model.save_pretrained(str(out_dir))
                tok.save_pretrained(str(out_dir))
                print("  saved best adapter (dev loss %.3f) -> %s" % (dl, out_dir))
            else:
                print("  dev loss did not improve; keeping the earlier adapter")
    except (torch.cuda.OutOfMemoryError, torch.AcceleratorError):
        print("\nOUT OF GPU MEMORY.")
        print("Try, in this order:")
        print("  python train_explainer.py --max-seq 768")
        print("  python train_explainer.py --model Qwen/Qwen2.5-0.5B-Instruct --out models/explainer_lora_05b")
        print("Close other programs (browser, games) that use the GPU, then rerun.")
        sys.exit(1)

    with open("reports/train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "dev_loss"])
        w.writerows(log_rows)
    print("\nTraining finished in %d minutes. Best dev loss %.3f." % ((time.time() - t0) // 60, best))
    print("Adapter: %s" % out_dir)
    print("Next: python eval_explainer.py --systems template,base,lora,hybrid")


if __name__ == "__main__":
    main()
