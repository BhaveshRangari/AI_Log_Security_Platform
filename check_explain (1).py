"""
check_explain.py  -  final check of the explanation layer, the way the GUI uses it.

    venv_llm\\Scripts\\python.exe check_explain.py            # 12 test days
    venv_llm\\Scripts\\python.exe check_explain.py --n 30

For each test day it calls explain_packet() (local model first, template fallback) and checks the
result: four parts, every fact supported by the packet, no accusing words. Prints a summary.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import config
from src.explain import (backend_status, explain_packet, find_unsupported,
                         has_four_parts)

ACCUSING = re.compile(r"\b(guilty|malicious|insider|stole|stolen|definitely|criminal|attacker)\b", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--data-dir", default="data/explain")
    args = ap.parse_args()

    p = Path(args.data_dir) / "packets_test.jsonl"
    if not p.exists():
        sys.exit("Missing %s" % p)
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    packets = [r["packet"] if "packet" in r else r for r in rows]
    # flagged days first, so the model (not just the template) gets exercised
    packets = ([x for x in packets if x["flags"]["confidence"] != "Low"] + packets)[:args.n]

    st = backend_status()
    print("Backend:", st)
    if not st.get("local_ready"):
        print("NOTE: local model not found in Ollama; every answer will use the template.\n")

    used, problems = {}, 0
    for i, pk in enumerate(packets, 1):
        r = explain_packet(pk)
        text = r["text"]
        why = []
        if not has_four_parts(text):
            why.append("missing part")
        bad = find_unsupported(text, pk)
        if bad:
            why.append("unsupported: %s" % bad)
        if ACCUSING.search(text):
            why.append("accusing word")
        used[r["backend_used"]] = used.get(r["backend_used"], 0) + 1
        problems += bool(why)
        print("%2d/%d  %-22s %s" % (i, len(packets), r["backend_used"], "OK" if not why else "PROBLEM " + "; ".join(why)))
        if why:
            print("       day: %s %s | note: %s" % (pk.get("user"), pk.get("date"), r.get("note") or "-"))
            for item in bad:
                token = item.split(" ", 1)[1]
                for line in text.split("\n"):
                    if re.search(r"(?<![\w.:])" + re.escape(token) + r"(?![\w.:])", line):
                        print("       -> %s" % line[:230])
                        break

    print("\nSummary:", used, "| days with a problem:", problems, "of", len(packets))
    print("RESULT:", "PASS" if problems == 0 else "FAIL - see lines marked PROBLEM")


if __name__ == "__main__":
    main()
