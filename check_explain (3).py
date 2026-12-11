"""
check_explain.py - final check of the explanation layer (PASS/FAIL list, writes nothing).

    venv_llm\\Scripts\\python.exe check_explain.py
    venv_llm\\Scripts\\python.exe check_explain.py --real-stop     (you stopped Ollama yourself first)

Checks: Ollama + model, 3 insider days + 3 normal days end to end (format, faithfulness, seconds),
fallback when the server is down, no label field in any packet, and that the files fit together.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import config

RESULTS = []
ACCUSING = re.compile(r"\b(guilty|malicious|insider|stole|stolen|definitely|criminal|attacker)\b", re.I)
LABEL_KEYS = {"is_insider", "insider", "scenario", "positive", "malicious", "label", "ground_truth", "answer"}


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, ("  -  " + str(detail)) if detail else ""))
    return bool(ok)


def label_keys_in(obj, path="packet"):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in LABEL_KEYS:
                bad.append(path + "." + str(k))
            bad += label_keys_in(v, path + "." + str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += label_keys_in(v, path + "[%d]" % i)
    return bad


def load_packets(data_dir):
    out = []
    for split in ("test", "dev", "train"):
        p = Path(data_dir) / ("packets_%s.jsonl" % split)
        if p.exists():
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    out.append(r["packet"] if "packet" in r else r)
    return out


def insider_days():
    # (user, date) pairs of the answer key; used ONLY to pick test days, never given to the model
    path = Path(getattr(config, "DEMO_DIR", "data/demo")) / "malicious_events_ground_truth.csv"
    if not path.exists():
        return set()
    import pandas as pd
    t = pd.read_csv(path, dtype={"Username": str})
    if "own_account" in t.columns:
        t = t[t["own_account"].astype(str).str.lower() == "true"]
    t["d"] = pd.to_datetime(t["Timestamp"]).dt.strftime("%Y-%m-%d")
    return set(zip(t["Username"].str.strip().str.upper(), t["d"]))


def run_day(pk, ex):
    started = time.time()
    r = ex.explain_packet(pk)
    secs = time.time() - started
    text = r["text"]
    problems = []
    if not ex.has_four_parts(text):
        problems.append("missing part")
    if not r["verified"]:
        problems.append("not faithful: %s" % r["unsupported"])
    if ACCUSING.search(text):
        problems.append("accusing word")
    return r, secs, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/explain")
    ap.add_argument("--real-stop", action="store_true", help="Ollama is already stopped: skip the simulated outage")
    args = ap.parse_args()

    print("1. files fit together")
    try:
        from src import explain as ex
        from src import evidence as ev
        import validate_explanations as ve
        ok = True
    except Exception as e:
        ok = False
        print("  import error:", type(e).__name__, e)
    if not check("src.explain, src.evidence, validate_explanations import without error", ok):
        sys.exit("Cannot continue.")
    for name in ("backend_status", "explain_packet", "explain_day", "batch_explain", "backend_status", "local_model_ready",
                 "ask_local", "find_unsupported", "has_four_parts", "split_parts", "SYSTEM_PROMPT"):
        check("src.explain.%s exists" % name, hasattr(ex, name))
    for name in ("build_packet", "packet_to_prompt"):
        check("src.evidence.%s exists" % name, hasattr(ev, name))
    for name in ("check_answer", "read_jsonl"):
        check("validate_explanations.%s exists" % name, hasattr(ve, name))
    for name in ("LOCAL_MODEL_NAME", "OLLAMA_URL", "EXPLAIN_BACKEND", "EXPLAIN_FALLBACK_CHAIN", "LOCAL_TIMEOUT_SECONDS"):
        check("config.%s is set" % name, hasattr(config, name), getattr(config, name, "missing"))

    print("\n2. Ollama and the model")
    ready = ex.local_model_ready()
    check("Ollama is running and has model '%s'" % ex._model_name(), ready,
          "" if ready else "start Ollama and run:  ollama list")

    print("\n3. test days end to end")
    packets = load_packets(args.data_dir)
    if not check("evidence packets found in " + args.data_dir, packets):
        sys.exit("Cannot continue.")
    key = insider_days()
    ins = [p for p in packets if (str(p["user"]).upper(), str(p["date"])) in key]
    ins.sort(key=lambda p: p["flags"]["rule_level"] not in ("Medium", "High"))
    if len(ins) < 3:
        print("  (answer key not found or too few insider days; using the highest-rule-score days instead)")
        ins = sorted(packets, key=lambda p: -p["flags"].get("rule_score", 0))
    ins = ins[:3]
    normal = [p for p in packets if p["flags"]["rule_level"] == "Low" and (str(p["user"]).upper(), str(p["date"])) not in key][:3]
    check("3 insider-type days and 3 normal days selected", len(ins) == 3 and len(normal) == 3)

    times = []
    for kind, group in (("insider day", ins), ("normal day", normal)):
        for pk in group:
            r, secs, problems = run_day(pk, ex)
            times.append(secs)
            label = "%s %s %s (%s) -> %s, %.1f s" % (kind, pk["user"], pk["date"], pk["flags"]["rule_level"], r["backend_used"], secs)
            check(label + ": 4 parts, faithful, no accusing words", not problems, "; ".join(problems))
    limit = getattr(config, "LOCAL_TIMEOUT_SECONDS", 90)
    check("slowest answer %.1f s is under the %s s limit" % (max(times), limit), max(times) < limit)

    # explain_day (Prompt 8 interface)
    d = ex.explain_day(ins[0])
    check("explain_day returns explanation, backend_used, faithful",
          all(k in d for k in ("explanation", "backend_used", "faithful")) and isinstance(d["faithful"], bool),
          "%s, faithful=%s" % (d.get("backend_used"), d.get("faithful")))

    print("\n4. fallback when Ollama is down")
    saved_url = config.OLLAMA_URL
    try:
        if not args.real_stop:
            config.OLLAMA_URL = "http://127.0.0.1:9"        # nothing listens here = server down
        ex._ready_cache.update(time=0.0, value=False)
        pk = ins[0]
        started = time.time()
        r = ex.explain_packet(pk)
        d = ex.explain_day(pk)
        secs = time.time() - started
        check("server down: still returns a verified text from the template", r["verified"] and r["backend_used"] == "rule-based template",
              r["backend_used"])
        check("server down: explain_day falls back and stays faithful", d["faithful"] and d["backend_used"] == "rule-based template")
        check("server down: answered quickly (%.1f s)" % secs, secs < 15)
    finally:
        config.OLLAMA_URL = saved_url
        ex._ready_cache.update(time=0.0, value=False)

    print("\n5. no label leaks")
    bad = []
    for pk in packets:
        bad += label_keys_in(pk)
    check("no label-like key in any of %d packets" % len(packets), not bad, bad[:3])
    prompt = ev.packet_to_prompt(ins[0]).lower()
    check("the model prompt has no word 'insider' or 'malicious'", "insider" not in prompt and "malicious" not in prompt)

    passed = sum(RESULTS)
    print("\n%d of %d checks passed" % (passed, len(RESULTS)))
    print("RESULT:", "PASS" if passed == len(RESULTS) else "FAIL - see the [FAIL] lines")


if __name__ == "__main__":
    main()
