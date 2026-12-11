# teacher_tools.py  --  makes the "teacher" step (Phase 3) short
#
#   python teacher_tools.py prep      ONE time: copies every chunk into data\explain\chunks_ready\ with the
#                                     instructions already written at the top of the file
#   python teacher_tools.py file      after each download: moves the new answer file(s) from your Downloads
#                                     folder (or the project folder) into data\explain\teacher\ with the next number
#
# Per chunk you then only do:  1) attach the chunk_ready file in a new chat and send the one line below
#                              2) click Download on the answer
#                              3) python teacher_tools.py file

import argparse
import json
import re
import shutil
from pathlib import Path

import config

BASE = Path(config.BASE_DIR) / "data" / "explain"

INSTRUCTIONS = """You are writing training answers for a small model that explains employee-day security flags.
For EACH packet at the end of this file, write an explanation in exactly this format, under 120 words:
Summary: one sentence on what happened that day.
Evidence: 2 to 4 facts copied from the packet (times, counts, sites, devices, comparison with the person's own normal).
Why it matters: one sentence linking the evidence to the flags that fired.
Caveat: one sentence on what this does NOT prove (benign explanations, limits of the signal).
HARD RULES: use ONLY facts in the packet; copy numbers and times exactly; never say the person is malicious or guilty; describe the forest only as "the model marked the day unusual", never as having found a specific feature; never invent intent, files or sites; if the day is not flagged and looks routine, say so plainly in Summary and keep Evidence short.
Output: a downloadable JSON Lines file, one line per packet: {"id": "<packet id>", "explanation": "<text with \\n between parts>"}. Cover EVERY packet, in order. No other text inside the file.

===== PACKETS =====
"""


def prep():
    src = BASE / "chunks"
    out = BASE / "chunks_ready"
    files = sorted(src.glob("chunk_*.txt"))
    if not files:
        raise SystemExit("No chunk files in " + str(src) + ". Run build_explain_dataset.py first.")
    out.mkdir(exist_ok=True)
    for f in files:
        (out / f.name).write_text(INSTRUCTIONS + "\n" + f.read_text(encoding="utf-8"), encoding="utf-8")
    print("Wrote " + str(len(files)) + " files to " + str(out))
    print("In a new chat attach one of them and send:   Do exactly what the attached file says.")


def read_ids(path):
    # ids in a teacher-style file, or None if it is not one
    ids = []
    try:
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or "id" not in row or "explanation" not in row:
                    return None
                ids.append(str(row["id"]))
    except Exception:
        return None
    return ids or None


def file_downloads():
    teacher = BASE / "teacher"
    teacher.mkdir(parents=True, exist_ok=True)
    existing = set()
    numbers = [0]
    for f in teacher.glob("teacher_*.jsonl"):
        existing.update(read_ids(f) or [])
        m = re.match(r"teacher_(\d+)", f.stem)
        if m:
            numbers.append(int(m.group(1)))
    next_no = max(numbers) + 1

    places = [Path.home() / "Downloads", Path(config.BASE_DIR)]
    found = sorted((p for d in places if d.exists() for p in d.glob("*.jsonl")), key=lambda p: p.stat().st_mtime)
    moved = 0
    for p in found:
        ids = read_ids(p)
        if ids is None:
            continue                                             # not a teacher answer file: leave it alone
        if not (set(ids) - existing):
            print("Skipped " + p.name + ": all its packets are already filed.")
            continue
        dest = teacher / ("teacher_" + format(next_no, "03d") + ".jsonl")
        shutil.move(str(p), str(dest))
        existing.update(ids)
        note = "" if len(ids) == 40 else "   <-- " + str(len(ids)) + " lines, not 40: is the answer complete?"
        print("Filed " + p.name + " -> " + dest.name + "  (" + str(len(ids)) + " answers)" + note)
        next_no += 1
        moved += 1
    if not moved:
        print("No new answer file found in Downloads or the project folder.")
    print("Teacher files so far: " + str(len(list(teacher.glob("teacher_*.jsonl")))) + ".  Check them with:  python validate_explanations.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prep", "file"])
    args = ap.parse_args()
    prep() if args.action == "prep" else file_downloads()
