"""Build train.jsonl / val.jsonl from chunk_*.txt packets + train_answers.jsonl.
Usage: python build_dataset.py <folder with chunk_*.txt> <train_answers.jsonl>
Writes train.jsonl and val.jsonl next to this script (chat format)."""
import sys, re, json, glob, os, random

SYSTEM = ("You explain employee-day security flags. Use only facts in the packet, copy numbers and times exactly, "
          "never call the person malicious or guilty, and describe the forest only as 'the model marked the day unusual'. "
          "Answer in exactly four lines: Summary, Evidence, Why it matters, Caveat. Under 120 words.")

folder, answers = sys.argv[1], sys.argv[2]
packets = {}
for f in glob.glob(os.path.join(folder, "*chunk_*.txt")):
    text = open(f, encoding="utf-8").read().replace("\r", "")
    for blk in text.split("[PACKET id=")[1:]:
        pid = blk.split("]", 1)[0]
        body = "[PACKET id=" + blk.split("[END]")[0].rstrip() + "\n[END]"
        packets[pid] = body

rows = []
for line in open(answers, encoding="utf-8"):
    if not line.strip():
        continue
    d = json.loads(line)
    if d["id"] not in packets:
        print("missing packet:", d["id"]); continue
    rows.append((d["id"].split("_")[0], {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": packets[d["id"]]},
        {"role": "assistant", "content": d["explanation"]}]}))

users = sorted({u for u, _ in rows})
random.seed(7); random.shuffle(users)
val_users = set(users[:max(1, round(len(users) * 0.1))])
here = os.path.dirname(os.path.abspath(__file__))
tr = [r for u, r in rows if u not in val_users]
va = [r for u, r in rows if u in val_users]
for name, data in (("train.jsonl", tr), ("val.jsonl", va)):
    with open(os.path.join(here, name), "w", encoding="utf-8") as fh:
        for r in data: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"packets {len(packets)}, examples {len(rows)}, train {len(tr)}, val {len(va)}, val users {len(val_users)}/{len(users)}")
