# validate_explanations.py  --  CHECK THE TEACHER ANSWERS AND BUILD THE TRAINING FILES  (Phase 4)
#
#     python validate_explanations.py
#
# Reads   data\explain\packets_train/dev/test.jsonl      (the evidence packets)
#         data\explain\teacher\*.jsonl                    (the answers written by Claude)
# Keeps only the answers that pass ALL checks:
#   - valid JSON line with an "id" that belongs to a packet, and the id appears only once
#   - all four parts present: Summary, Evidence, Why it matters, Caveat
#   - at most 130 words
#   - every number, clock time, website and employee ID is found in its own packet
#   - no accusing words (guilty, malicious, insider, stole, definitely ...) unless negated ("does not prove malicious intent")
# Writes  data\explain\sft_train.jsonl, sft_dev.jsonl, sft_test.jsonl   (what the model is trained on)
#         data\explain\rejected.txt                       (id and reason of every rejected answer)
#         data\explain\regen\regen_001.txt ...            (the rejected packets again, ready to paste into a chat)
#         data\explain\validation_report.txt
#
# Nothing is changed in the packets or the teacher files. Run it again after adding more teacher files.

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import config
from src.evidence import packet_to_prompt
from src.explain import SYSTEM_PROMPT, find_unsupported, has_four_parts, split_parts

SPLITS = ["train", "dev", "test"]
MAX_WORDS = 130
FORBIDDEN = re.compile(r"\b(guilty|malicious|insiders?|stole|stolen|definitely|culprit|criminal|fraud(?:ulent)?)\b", re.I)
NEGATION = re.compile(r"\b(not|no|never|nor|without|cannot|can't|isn't|doesn't|does not)\b", re.I)


def read_jsonl(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                bad += 1
    return rows, bad


def accusing_words(text):
    # returns the forbidden words that are NOT negated in the 40 characters before them
    found = []
    for m in FORBIDDEN.finditer(text):
        before = text[max(0, m.start() - 40):m.start()]
        if not NEGATION.search(before):
            found.append(m.group(1).lower())
    return found


def check_answer(text, packet):
    # returns a list of reasons the answer is rejected (empty list = accepted)
    reasons = []
    if not has_four_parts(text):
        reasons.append("missing part")
    if len(text.split()) > MAX_WORDS:
        reasons.append("too long (" + str(len(text.split())) + " words)")
    unsupported = find_unsupported(text, packet)
    if unsupported:
        reasons.append("not in packet: " + ", ".join(unsupported[:4]))
    bad = accusing_words(text)
    if bad:
        reasons.append("accusing word: " + ", ".join(sorted(set(bad))))
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(config.BASE_DIR) / "data" / "explain"))
    args = ap.parse_args()
    base = Path(args.dir)

    # ---- packets -----------------------------------------------------------
    packets, split_of = {}, {}
    for split in SPLITS:
        path = base / ("packets_" + split + ".jsonl")
        if not path.exists():
            raise SystemExit("Missing " + str(path) + "  - run build_explain_dataset.py first.")
        rows, _ = read_jsonl(path)
        for r in rows:
            packets[r["id"]] = r["packet"]
            split_of[r["id"]] = split
    print("Packets: " + str(len(packets)))

    # ---- teacher answers ---------------------------------------------------
    files = sorted((base / "teacher").glob("*.jsonl"))
    if not files:
        raise SystemExit("No teacher files found in " + str(base / "teacher"))
    answers, bad_lines, seen = [], 0, set()
    rejected = []                                           # (id, reason)
    reasons_count = Counter()
    for f in files:
        rows, bad = read_jsonl(f)
        bad_lines += bad
        for r in rows:
            rid = str(r.get("id", "")).strip()
            text = str(r.get("explanation", "")).replace("\\n", "\n").strip()
            if rid not in packets:
                rejected.append((rid or "(no id)", "unknown id"))
                reasons_count["unknown id"] += 1
                continue
            if rid in seen:
                rejected.append((rid, "duplicate id"))
                reasons_count["duplicate id"] += 1
                continue
            seen.add(rid)
            answers.append((rid, text))
    if bad_lines:
        reasons_count["unreadable line"] += bad_lines
        rejected.append(("(" + str(bad_lines) + " lines)", "unreadable JSON line"))

    # ---- the checks --------------------------------------------------------
    accepted = {s: [] for s in SPLITS}
    rejected_ids = []
    for rid, text in answers:
        problems = check_answer(text, packets[rid])
        if problems:
            rejected.append((rid, "; ".join(problems)))
            rejected_ids.append(rid)
            for p in problems:
                reasons_count[p.split(":")[0].split(" (")[0]] += 1
            continue
        packet = packets[rid]
        accepted[split_of[rid]].append({"messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": packet_to_prompt(packet)},
            {"role": "assistant", "content": text},
        ]})

    # ---- write -------------------------------------------------------------
    for split in SPLITS:
        with open(base / ("sft_" + split + ".jsonl"), "w", encoding="utf-8") as f:
            for row in accepted[split]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (base / "rejected.txt").write_text("\n".join(i + "\t" + why for i, why in rejected), encoding="utf-8")

    regen_dir = base / "regen"
    regen_dir.mkdir(exist_ok=True)
    for old in regen_dir.glob("regen_*.txt"):
        old.unlink()
    for n, start in enumerate(range(0, len(rejected_ids), 40), 1):
        blocks = ["[PACKET id=" + rid + "]\n" + packet_to_prompt(packets[rid]) + "\n[END]" for rid in rejected_ids[start:start + 40]]
        (regen_dir / ("regen_" + format(n, "03d") + ".txt")).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")

    answered_ids = {rid for rid, _ in answers}
    waiting = {s: sum(1 for i, sp in split_of.items() if sp == s and i not in answered_ids) for s in SPLITS}
    n_ok = sum(len(v) for v in accepted.values())
    lines = ["Validation report",
             "Teacher files: " + str(len(files)) + " | answers read: " + str(len(answers)) + " | ACCEPTED: " + str(n_ok)
             + " | rejected: " + str(len(rejected_ids)) + " | other problems: " + str(len(rejected) - len(rejected_ids)),
             "", "ACCEPTED PER SPLIT (still waiting for a teacher answer)"]
    for s in SPLITS:
        lines.append("  " + format(s, "6") + format(len(accepted[s]), ">5") + "   (" + str(waiting[s]) + " packets have no answer yet)")
    lines += ["", "REASONS FOR REJECTION"]
    lines += ["  " + format(why, "34") + format(n, ">5") for why, n in reasons_count.most_common()] if reasons_count else ["  none"]
    if rejected_ids:
        lines += ["", "The rejected packets are in " + str(regen_dir) + " - paste them into a chat with the teacher prompt again."]
    (base / "validation_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nWrote sft_train.jsonl, sft_dev.jsonl, sft_test.jsonl, rejected.txt and validation_report.txt in " + str(base))


if __name__ == "__main__":
    main()
