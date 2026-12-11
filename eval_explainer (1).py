# eval_explainer.py  --  HOW GOOD IS THE EXPLAINER?  (Phase 6, numbers for your report)
#
#     python eval_explainer.py                      template + base model + our LoRA model + hybrid
#     python eval_explainer.py --limit 20           quick test on 20 examples first
#     python eval_explainer.py --systems template   only the rule-based writer (no GPU needed)
#     python eval_explainer.py --ollama-model explainer-q4     also test the exported GGUF model (Phase 7)
#
# It runs on data\explain\sft_test.jsonl: employees the model never saw in training or tuning.
# Systems compared
#   template   the rule-based writer (src/explain.py), fills facts into fixed sentences
#   base       Qwen2.5-1.5B-Instruct as downloaded, same prompt, NOT fine-tuned
#   lora       our fine-tuned model (models\explainer_lora)
#   hybrid     the design we use in the GUI: the model on Medium/High days, the template on Low days
#              or when the model's answer fails the strict check
#   ollama     (optional) the exported model served by Ollama
# Metrics (all use the same checks as validate_explanations.py)
#   format      all four parts present            len<=130   at most 130 words
#   faith items share of numbers / times / sites / employee IDs in the answer that exist in the packet
#   faith ans   share of answers in which EVERYTHING is supported
#   forbidden   share of answers with an accusing word (guilty, malicious ...) that is not negated
#   all pass    format + length + faithful + no accusing word  (what the validator would accept)
# Writes reports\explainer_eval.txt and reports\explainer_samples.md
#
# Needs the training venv (torch, transformers, peft, bitsandbytes) for base / lora. About 5-12 seconds per answer
# per model on a 4 GB GPU, so 100 test examples take roughly 10-20 minutes per model.

import argparse
import json
import random
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

import config
from src.evidence import packet_to_prompt
from src.explain import SYSTEM_PROMPT, _facts, find_unsupported, has_four_parts, template_explanation
from validate_explanations import MAX_WORDS, accusing_words, check_answer, read_jsonl

TARGET_FORMAT = 0.98
TARGET_FAITH = 0.95
HEADER = re.compile(r"DAY user=(\S+) date=(\d{4})-(\d{2})-(\d{2})")


# ---------------------------------------------------------------------------
# data: the test examples, each with its packet (needed for the template and the fact check)
# ---------------------------------------------------------------------------
def load_examples(data_dir, limit):
    packets = {}
    for r in read_jsonl(data_dir / "packets_test.jsonl")[0]:
        packets[r["id"]] = r["packet"]
    examples, unmatched = [], 0
    for row in read_jsonl(data_dir / "sft_test.jsonl")[0]:
        msgs = row["messages"]
        m = HEADER.search(msgs[1]["content"])
        pid = (m.group(1) + "_" + m.group(2) + m.group(3) + m.group(4)) if m else None
        if pid not in packets:
            unmatched += 1
            continue
        examples.append({"id": pid, "packet": packets[pid], "messages": msgs})
    if unmatched:
        print("  warning: " + str(unmatched) + " test rows have no matching packet and are skipped")
    if not examples:
        raise SystemExit("No test examples found. Run validate_explanations.py first (sft_test.jsonl must have rows).")
    return examples[:limit] if limit else examples


# ---------------------------------------------------------------------------
# generators
# ---------------------------------------------------------------------------
def template_outputs(examples):
    return [(template_explanation(ex["packet"]), 0.0) for ex in examples]


def load_base_model(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Run  python check_gpu.py  and use the (venv_llm) environment.")
    tok = AutoTokenizer.from_pretrained(model_name)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    kwargs = dict(quantization_config=bnb, device_map={"": 0})
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, **kwargs)
    except TypeError:                                         # older transformers call it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, **kwargs)
    model.eval()
    return model, tok


def model_outputs(model, tok, examples, max_new_tokens, temperature, label):
    import torch
    gen = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.eos_token_id, "do_sample": temperature > 0}
    if temperature > 0:
        gen.update(temperature=temperature, top_p=0.9)
    results = []
    for i, ex in enumerate(examples, 1):
        prompt = tok.apply_chat_template(ex["messages"][:2], tokenize=False, add_generation_prompt=True)   # system + packet, as in training
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, **gen)
        torch.cuda.synchronize()
        secs = time.time() - t0
        text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        results.append((text, secs))
        print("\r  " + label + ": " + str(i) + "/" + str(len(examples)) + " (" + format(secs, ".1f") + " s)   ", end="", flush=True)
    print()
    return results


def ollama_outputs(model_name, examples, max_new_tokens, temperature):
    url = getattr(config, "OLLAMA_URL", "http://localhost:11434") + "/api/chat"
    results = []
    for i, ex in enumerate(examples, 1):
        body = json.dumps({"model": model_name, "stream": False,
                           "options": {"temperature": temperature, "num_ctx": 2048, "num_predict": max_new_tokens},
                           "messages": ex["messages"][:2]}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=300) as r:
            text = json.loads(r.read().decode("utf-8"))["message"]["content"].strip()
        results.append((text, time.time() - t0))
        print("\r  ollama: " + str(i) + "/" + str(len(examples)), end="", flush=True)
    print()
    return results


def hybrid_outputs(examples, lora):
    # the GUI design: model on Medium/High days, template on Low days or when the model's answer fails the check
    results, stats = [], Counter()
    for ex, (text, secs) in zip(examples, lora):
        packet = ex["packet"]
        if packet["flags"]["confidence"] == "Low":
            results.append((template_explanation(packet), 0.0))
            stats["low_day_template"] += 1
        elif check_answer(text, packet):
            results.append((template_explanation(packet), secs))
            stats["failed_check_template"] += 1
        else:
            results.append((text, secs))
            stats["model_text_used"] += 1
    return results, stats


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def score(results, examples):
    n = len(results)
    fmt = lens = clean = forb = allp = items = bad_items = 0
    words, secs, bad_counter = [], [], Counter()
    for (text, sec), ex in zip(results, examples):
        packet = ex["packet"]
        w = len(text.split())
        words.append(w)
        secs.append(sec)
        fmt += bool(has_four_parts(text))
        lens += w <= MAX_WORDS
        times, numbers, sites, users = _facts(text)
        items += len(times) + len(numbers) + len(sites) + len(users)
        bad = find_unsupported(text, packet)
        bad_items += len(bad)
        clean += not bad
        bad_counter.update(bad)
        forb += bool(accusing_words(text))
        allp += not check_answer(text, packet)
    return {"n": n, "format": fmt / n, "len": lens / n, "faith_items": 1 - bad_items / max(items, 1), "faith_ans": clean / n,
            "forbidden": forb / n, "all_pass": allp / n, "words": sum(words) / n, "secs": sum(secs) / n, "bad": bad_counter}


def pct(x):
    return format(x * 100, "5.1f") + "%"


def write_reports(scores, examples, outputs, hybrid_stats, args, out_dir):
    out_dir.mkdir(exist_ok=True)
    lines = ["Explainer evaluation", "Test examples: " + str(len(examples)) + " (employees never seen in training)",
             "Base model: " + args.model + " | adapter: " + args.adapter + " | decoding: "
             + ("greedy" if args.temperature == 0 else "temperature " + str(args.temperature)), ""]
    head = format("system", "<10") + "".join(format(h, ">12") for h in ("format", "len<=" + str(MAX_WORDS), "faith items", "faith ans", "forbidden", "all pass", "avg words", "sec/answer"))
    lines.append(head)
    lines.append("-" * len(head))
    for name, s in scores.items():
        lines.append(format(name, "<10") + "".join(format(v, ">12") for v in (pct(s["format"]), pct(s["len"]), pct(s["faith_items"]), pct(s["faith_ans"]),
                                                                          pct(s["forbidden"]), pct(s["all_pass"]), format(s["words"], ".0f"), format(s["secs"], ".1f"))))

    lines += ["", "Targets for the fine-tuned model: format >= " + str(int(TARGET_FORMAT * 100)) + "%, faith items >= " + str(int(TARGET_FAITH * 100)) + "%"]
    if "lora" in scores:
        s = scores["lora"]
        ok_f, ok_t = s["format"] >= TARGET_FORMAT, s["faith_items"] >= TARGET_FAITH
        lines.append("  format: " + ("MET" if ok_f else "MISSED") + " | faithfulness: " + ("MET" if ok_t else "MISSED"))
        advice = []
        if not ok_f:
            advice.append("Format missed: train for another epoch or add more teacher answers; check that the system prompt in training is the same as SYSTEM_PROMPT in src/explain.py.")
        if s["len"] < 0.9:
            advice.append("Answers run too long: add examples with short answers or lower --max-new-tokens; a third epoch usually tightens the style.")
        if not ok_t:
            advice.append("Faithfulness missed: keep decoding greedy (temperature 0, the default here); add more examples of busy days (many events); "
                          "the strict check plus the template fallback (hybrid row) already stops unsupported text reaching the GUI.")
        if s["forbidden"] > 0:
            advice.append("Accusing words appear: add examples that show careful wording, or keep the check that rejects them.")
        if not advice:
            advice.append("Both targets met. Use the hybrid design in the GUI.")
        lines += ["", "What to change"] + ["  - " + a for a in advice]
        if s["bad"]:
            lines += ["", "Most common unsupported items in the lora answers (what the model invented):"]
            lines += ["  " + format(item, "<24") + format(c, ">4") for item, c in s["bad"].most_common(8)]
    if hybrid_stats:
        total = sum(hybrid_stats.values())
        lines += ["", "Hybrid breakdown (" + str(total) + " days): model text used " + str(hybrid_stats["model_text_used"])
                  + " | template because the day is Low " + str(hybrid_stats["low_day_template"])
                  + " | template because the model's answer failed the check " + str(hybrid_stats["failed_check_template"])]
    if len(examples) < 30:
        lines += ["", "Note: only " + str(len(examples)) + " test examples, so every percentage can move a lot. Collect more teacher answers for a firmer result."]
    if "template" in scores and scores["template"]["len"] < 0.9:
        lines += ["", "Note: the template writer is wordier than the 120-word target (see len<=" + str(MAX_WORDS) + "); it is correct and verified, just long."]
    (out_dir / "explainer_eval.txt").write_text("\n".join(lines), encoding="utf-8")

    # ---- samples for manual reading
    rng = random.Random(7)
    picks = rng.sample(range(len(examples)), min(args.samples, len(examples)))
    md = ["# Explainer samples (10 random test days)", "", "Read these yourself: the numbers do not show whether an explanation is useful.", ""]
    for i in picks:
        ex = examples[i]
        md += ["## " + ex["id"], "", "```", packet_to_prompt(ex["packet"]), "```", ""]
        md += ["**Teacher (Claude, reference)**", "", "> " + ex["messages"][2]["content"].replace("\n", "\n> "), ""]
        for name, res in outputs.items():
            text = res[i][0]
            problems = check_answer(text, ex["packet"])
            md += ["**" + name + "**" + ("  (check failed: " + "; ".join(problems) + ")" if problems else "  (check passed)"), "", "> " + text.replace("\n", "\n> "), ""]
    (out_dir / "explainer_samples.md").write_text("\n".join(md), encoding="utf-8")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="template,base,lora,hybrid")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=str(Path(config.BASE_DIR) / "models" / "explainer_lora"))
    ap.add_argument("--ollama-model", default=None, help="also evaluate this model served by Ollama (after Phase 7)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N test examples")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (recommended)")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--data-dir", default=str(Path(config.BASE_DIR) / "data" / "explain"))
    args = ap.parse_args()

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    examples = load_examples(Path(args.data_dir), args.limit)
    print("Evaluating on " + str(len(examples)) + " test examples")

    outputs, hybrid_stats = {}, None
    if "template" in systems:
        outputs["template"] = template_outputs(examples)

    want_model = [s for s in ("base", "lora") if s in systems or (s == "lora" and "hybrid" in systems)]
    if want_model:
        print("Loading " + args.model + " in 4-bit ...")
        model, tok = load_base_model(args.model)
        if "base" in want_model:
            outputs["base"] = model_outputs(model, tok, examples, args.max_new_tokens, args.temperature, "base")
        if "lora" in want_model:
            if not Path(args.adapter).exists():
                print("  no adapter at " + args.adapter + " - train first (Phase 5). Skipping lora and hybrid.")
            else:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, args.adapter)
                model.eval()
                outputs["lora"] = model_outputs(model, tok, examples, args.max_new_tokens, args.temperature, "lora")
    if "hybrid" in systems and "lora" in outputs:
        outputs["hybrid"], hybrid_stats = hybrid_outputs(examples, outputs["lora"])
    if args.ollama_model:
        outputs["ollama"] = ollama_outputs(args.ollama_model, examples, args.max_new_tokens, args.temperature)

    # keep a fixed order in the report; "lora" must exist for the target check
    order = [s for s in ("template", "base", "lora", "hybrid", "ollama") if s in outputs]
    outputs = {s: outputs[s] for s in order}
    scores = {s: score(outputs[s], examples) for s in order}
    report = write_reports(scores, examples, outputs, hybrid_stats, args, Path(config.REPORTS_DIR))
    print("\n" + report)
    print("\nSaved reports\\explainer_eval.txt and reports\\explainer_samples.md")


if __name__ == "__main__":
    main()
