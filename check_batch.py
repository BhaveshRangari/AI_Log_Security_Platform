"""check_batch.py - tests explain_day on 6 saved test packets"""
import json
from src.explain import explain_day

rows = [json.loads(l) for l in open("data/explain/packets_test.jsonl", encoding="utf-8") if l.strip()]
packets = [r.get("packet", r) for r in rows][:6]
bad = 0
for p in packets:
    r = explain_day(p)
    print(p["user"], p["date"], p["flags"]["rule_level"], "->", r["backend_used"], "| faithful:", r["faithful"])
    bad += not r["faithful"]
print("PASS" if bad == 0 else "FAIL: %d not faithful" % bad)
