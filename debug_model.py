"""
debug_model.py  -  shows what the local model really writes and why the checker accepts or rejects it.

    venv_llm\\Scripts\\python.exe debug_model.py          # 6 Medium/High test days
    venv_llm\\Scripts\\python.exe debug_model.py --n 10
"""
import argparse
import json
from pathlib import Path

from src.explain import (_forest_wording_ok, ask_local, find_unsupported,
                         strict_problems)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(Path("data/explain/packets_test.jsonl"), encoding="utf-8") if l.strip()]
    packets = [r["packet"] if "packet" in r else r for r in rows]
    packets = [p for p in packets if p["flags"]["rule_level"] in ("Medium", "High")][:args.n]
    for i, pk in enumerate(packets, 1):
        text = ask_local(pk)
        f = pk["flags"]
        print("=" * 78)
        print("%d/%d  %s %s | rules %s | forest anomaly: %s" % (i, len(packets), pk["user"], pk["date"], f["rule_level"], f["forest_anomaly"]))
        print(text)
        print("-" * 78)
        print("verdict wording ok :", _forest_wording_ok(text, pk))
        print("strict problems    :", [p for p in strict_problems(text, pk) if not p.startswith("user id")])
        print("unsupported facts  :", find_unsupported(text, pk) or "none")


if __name__ == "__main__":
    main()
