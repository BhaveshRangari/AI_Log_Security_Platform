# explain.py  --  THE EXPLANATION LAYER  (turns an evidence packet into a short, checked explanation)
#
#     from src.explain import explain_packet
#     result = explain_packet(packet)            # packet comes from src/evidence.py
#
# Three writers, tried in this order:
#   1. LOCAL MODEL   our fine-tuned small model, served by Ollama on this PC (config.LOCAL_MODEL_NAME).
#                    In "auto" mode it is used only on days whose rule level is in config.LOCAL_MODEL_LEVELS
#                    (default Medium and High), because that is where it was measured to be reliable.
#   2. FACT WRITER   src/hybrid_explainer.py: fills ONLY facts of the packet into the four parts.
#   3. TEMPLATE      the original rule-based writer below (last resort).
#
# Every text, from every writer, is CHECKED against the packet: the strict checker in
# src/hybrid_explainer.py (format, length, banned words, invented ideas, every number / time / website /
# employee ID / score must exist in the packet, the forest verdict must match, shown-counts must be right)
# plus the original find_unsupported(). A text that fails is never shown: the next writer is used.
#
# Settings in config.py (all optional, all have defaults):
#     EXPLAIN_BACKEND = "auto"        "auto" (local on Medium/High, else fact writer) | "local" (local on every
#                                     level) | "template" (never call the model).  EXPLAIN_ENGINE also works:
#                                     "hybrid" = auto, "generator" = template.
#     LOCAL_MODEL_NAME = "explainer"  the name given to  ollama create
#     OLLAMA_URL = "http://localhost:11434"   (a value ending in /api/chat is also accepted)
#     LOCAL_MODEL_LEVELS = ("Medium", "High")
#     LOCAL_TIMEOUT_SECONDS = 90

import json
import re
import time
import urllib.request

import config
from src.evidence import _hhmm, packet_to_prompt
from src import hybrid_explainer as hx

# The prompt written for the first training run (kept because other scripts may import it).
SYSTEM_PROMPT = (
    "You are a security log analyst. You receive an evidence packet about ONE employee on ONE day. "
    "Write exactly four parts, each on its own line: Summary, Evidence, Why it matters, Caveat. "
    "Use at most 120 words in total. Use only facts that appear in the packet. "
    "Describe behaviour only; never say the person is guilty or malicious."
)
# The prompt the CURRENT local model ("explainer-q4", trained by train_explainer.py) was fine-tuned with.
# ask_local() sends this one, with the packet text from packet_to_prompt() (no [PACKET id=...] wrapper).
# (The older model used hx.TRAINED_SYSTEM_PROMPT and packet_prompt().)
LOCAL_SYSTEM_PROMPT = SYSTEM_PROMPT

PARTS = ["Summary", "Evidence", "Why it matters", "Caveat"]


def _setting(name, default):
    return getattr(config, name, default)


def _mode(backend=None):
    value = str(backend or _setting("EXPLAIN_BACKEND", _setting("EXPLAIN_ENGINE", "auto"))).strip().lower()
    return {"auto": "auto", "hybrid": "auto", "local": "local", "template": "template", "generator": "template"}.get(value, "auto")


def _base_url():
    url = str(_setting("OLLAMA_URL", "http://localhost:11434")).strip().rstrip("/")
    for tail in ("/api/chat", "/api/tags", "/api"):
        if url.endswith(tail):
            url = url[: -len(tail)]
    return url


def _model_name():
    return _setting("LOCAL_MODEL_NAME", "explainer")


# ---------------------------------------------------------------------------
# 1. the local model (Ollama)
# ---------------------------------------------------------------------------
_ready_cache = {"time": 0.0, "value": False}


def local_model_ready():
    # is Ollama running AND does it have our model?  (answer is remembered for 20 seconds)
    if time.time() - _ready_cache["time"] < 20:
        return _ready_cache["value"]
    ok = False
    try:
        with urllib.request.urlopen(_base_url() + "/api/tags", timeout=1.5) as r:
            names = [m.get("name", "") for m in json.loads(r.read().decode("utf-8")).get("models", [])]
        wanted = _model_name()
        ok = any(n == wanted or n.split(":")[0] == wanted for n in names)
    except Exception:
        ok = False
    _ready_cache.update(time=time.time(), value=ok)
    return ok


def backend_status():
    mode = _mode()
    ready = local_model_ready() if mode in ("auto", "local") else False
    return {"mode": mode, "model": _model_name(), "local_ready": bool(ready)}


def packet_prompt(packet):
    # the exact text block the model was trained on:  [PACKET id=...]  ...  [END]
    return hx.packet_text(packet_to_prompt(packet), packet["user"], packet["date"])


def ask_local(packet):
    body = json.dumps({
        "model": _model_name(),
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
        "messages": [{"role": "system", "content": LOCAL_SYSTEM_PROMPT},
                     {"role": "user", "content": packet_to_prompt(packet)}],
    }).encode("utf-8")
    req = urllib.request.Request(_base_url() + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=_setting("LOCAL_TIMEOUT_SECONDS", 90)) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"].strip()


# ---------------------------------------------------------------------------
# 2. the checker: is every fact in the text also in the packet?
# ---------------------------------------------------------------------------
_TIME = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_SITE = re.compile(r"\b[a-z0-9][a-z0-9\-]*(?:\.[a-z0-9\-]+)*\.(?:com|net|org|edu|gov|info|biz|us|uk|co|io)\b", re.I)
_USER = re.compile(r"\b[A-Z]{3}\d{4}\b")


def _facts(text):
    # everything checkable in a text: clock times, numbers, websites, employee IDs
    text = str(text)
    times = {format(int(h), "02d") + ":" + m for h, m in _TIME.findall(text)}
    without_times = _TIME.sub(" ", text)
    numbers = {float(n) for n in _NUMBER.findall(without_times)}
    sites = {s.lower() for s in _SITE.findall(text)}
    users = set(_USER.findall(text))
    return times, numbers, sites, users


def find_unsupported(text, packet):
    # returns a list of the things in `text` that are NOT in the packet (empty list = all supported)
    haystack = packet_to_prompt(packet) + "\n" + json.dumps(packet, default=str)
    h_times, h_numbers, h_sites, h_users = _facts(haystack)
    times, numbers, sites, users = _facts(text)
    bad = []
    bad += ["time " + t for t in sorted(times - h_times)]
    bad += ["number " + (str(int(n)) if n == int(n) else str(n)) for n in sorted(numbers - h_numbers)]
    bad += ["site " + s for s in sorted(sites - h_sites)]
    bad += ["employee " + u for u in sorted(users - h_users)]
    return bad


def _forest_wording_ok(text, packet):
    # accepts any plain wording of the anomaly model's verdict, but never the opposite of the real verdict
    t = text.lower()
    said_unusual = re.search(r"(?<!not )(?<!n't )\b(marked|flagged|found|finds|treats|treated|considers|considered|sees|saw|rated)\b[^.\n]*\bunusual", t)
    said_normal = (re.search(r"\b(did not|didn't|does not|not)\s+(mark|flag|find|treat|consider)\w*[^.\n]*\bunusual", t)
                   or re.search(r"\b(treats|treated|sees|saw|considers|considered|finds|found|rated)\b[^.\n]*\b(ordinary|normal|routine|typical)", t))
    if packet["flags"]["forest_anomaly"]:
        return bool(said_unusual) and not said_normal
    return bool(said_normal) and not said_unusual


def strict_problems(text, packet):
    # the strict checker (src/hybrid_explainer.py) on the packet text
    return hx.check(text, packet_prompt(packet))


def has_four_parts(text):
    return all(re.search(r"(?mi)^\s*" + re.escape(p) + r"\s*:", text) for p in PARTS)


def split_parts(text):
    # "Summary: ...\nEvidence: ..." -> {"Summary": "...", "Evidence": "...", ...}
    found = {}
    pattern = re.compile(r"(?mi)^\s*(" + "|".join(re.escape(p) for p in PARTS) + r")\s*:\s*")
    marks = list(pattern.finditer(text))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        name = next(p for p in PARTS if p.lower() == m.group(1).lower())
        found[name] = text[m.end():end].strip()
    return found


# ---------------------------------------------------------------------------
# 3. the original template writer (last resort; uses ONLY facts from the packet)
# ---------------------------------------------------------------------------
_LABEL = {
    "n_events": "total events", "after_hours_events": "after-hours events", "first_hour": "first activity",
    "last_hour": "last activity", "usb_events": "USB events", "web_events": "web visits",
    "file_events": "file accesses", "email_events": "emails", "external_emails": "outside emails",
    "suspicious_web": "suspicious site visits", "distinct_pcs": "different PCs",
}
_COUNT_LABEL = {"login": ("login event", "login events"), "usb": ("USB event", "USB events"), "web": ("web visit", "web visits"),
                "file": ("file access", "file accesses"), "email": ("email", "emails")}


def template_explanation(packet):
    f = packet["flags"]
    counts = packet["counts"]
    who = packet["user"] + (" (" + packet["role"] + ")" if packet.get("role") else "")
    timeline = packet.get("timeline") or []
    window = ""
    if timeline:
        window = " Activity ran from " + timeline[0][:5] + " to " + timeline[-1][:5] + "."

    # Summary
    if f["confidence"] == "Low" and f["rule_level"] == "Low" and not f["forest_anomaly"]:
        summary = "On " + packet["date"] + ", " + who + " had a routine day: neither the rules nor the anomaly model marked anything unusual." + window
    else:
        summary = ("On " + packet["date"] + ", " + who + " was flagged with " + f["confidence"] + " confidence. The rules rated the day "
                   + f["rule_level"] + " (score " + str(f["rule_score"]) + ") and the anomaly model "
                   + ("marked it unusual" if f["forest_anomaly"] else "did not mark it unusual") + "." + window)

    # Evidence
    shown = [str(n) + " " + _COUNT_LABEL[k][0 if n == 1 else 1] for k, n in counts.items() if n]
    evidence = ["Logged: " + ", ".join(shown) + "." if shown else "No events logged."]
    if packet.get("own_baseline_days", 0) < 10:
        evidence.append("There is too little history to compare this day with his own normal.")
    elif packet["deviations"]:
        parts = []
        for d in packet["deviations"]:
            if d["name"] in ("first_hour", "last_hour") and d["own_median"] is not None:
                today, usual = _hhmm(d["today"]), _hhmm(d["own_median"])
            else:
                today, usual = str(d["today"]), str(d["own_median"])
            parts.append(_LABEL.get(d["name"], d["name"]) + " " + today + " against his usual " + usual)
        evidence.append("Compared with his own normal: " + "; ".join(parts) + ".")
    else:
        evidence.append("Nothing differs much from his own usual day.")
    if f["rule_reasons"]:
        evidence.append("Rules that fired: " + "; ".join(f["rule_reasons"]) + ".")

    # Why it matters
    rules_high = f["rule_level"] == "High"
    if rules_high and f["forest_anomaly"]:
        why = "Two independent signals agree: the rules found risky behaviour and the model sees a day unlike the rest of the data, so this day deserves a human look."
    elif rules_high:
        why = "The rules found risky behaviour, but the model treats the day as ordinary, so the signal is weaker."
    elif f["forest_anomaly"]:
        why = "The model finds the day unusual but no strong rule fired, so this is a general departure from typical patterns rather than a known risky behaviour."
    elif f["rule_level"] == "Medium":
        why = "Some rules fired at a moderate level, but the model treats the day as ordinary, so no follow-up is needed on this alone."
    else:
        why = "No signal calls for follow-up."

    # Caveat
    caveat = "This is a pattern in the logs, not proof of intent; overtime or a one-off task could explain it."
    if f["forest_anomaly"]:
        caveat += " The anomaly model cannot say which feature made the day unusual."
    if any("not shown in the log text" in line for line in timeline):
        caveat += " The outside recipient of an email is not visible in the log text."
    if packet.get("omitted"):
        caveat += " " + str(packet["omitted"]) + " more events are not listed here."

    return "Summary: " + summary + "\nEvidence: " + " ".join(evidence) + "\nWhy it matters: " + why + "\nCaveat: " + caveat


# ---------------------------------------------------------------------------
# 4. the one function the rest of the project calls
# ---------------------------------------------------------------------------
def _result(text, backend_used, problems, note):
    return {"text": text, "parts": split_parts(text), "backend_used": backend_used,
            "verified": not problems, "unsupported": problems, "note": note}


def explain_packet(packet, backend=None):
    # returns {"text", "parts", "backend_used", "verified", "unsupported", "note"}
    #   backend_used is "local model" or "rule-based template"; text always passed the checks if verified is True
    mode = _mode(backend)
    levels = tuple(_setting("LOCAL_MODEL_LEVELS", ("Medium", "High")))
    level = packet["flags"]["rule_level"]
    note = ""

    wants_local = mode == "local" or (mode == "auto" and level in levels)
    if mode == "auto" and not wants_local:
        note = "Low-risk day: the rule-based text is shown (the local model is used on " + "/".join(levels) + " days)."
    if wants_local:
        if local_model_ready():
            started = time.time()
            try:
                text = ask_local(packet)
                # the screen already shows who the day is about, so an answer need not repeat the employee ID
                problems = [p for p in strict_problems(text, packet)
                            if not p.startswith("user id missing") and not p.startswith("forest is ")]
                # the strict checker wants one exact sentence for the anomaly verdict; accept any plain wording instead
                if not _forest_wording_ok(text, packet):
                    problems.append("the anomaly model's verdict is missing or wrong")
                problems += [p for p in find_unsupported(text, packet) if p not in problems]
                if not problems:
                    return _result(text, "local model", [],
                                   "Written by the local model in " + format(time.time() - started, ".1f") + " s and checked against the packet.")
                note = "The local model's answer failed the check (" + "; ".join(problems[:3]) + "), so the rule-based text is shown."
                print("\n[explain] rejected local answer for " + str(packet.get("user")) + " " + str(packet.get("date"))
                      + ": " + "; ".join(problems) + "\n" + text + "\n", flush=True)
            except Exception as e:
                note = "The local model did not answer (" + type(e).__name__ + "), so the rule-based text is shown."
        else:
            note = "The local model is not running, so the rule-based text is shown."

    # writer 2: facts of the packet only, same checker
    try:
        text = hx.generate(packet_prompt(packet))
        problems = strict_problems(text, packet)
        if not problems:
            return _result(text, "rule-based template", [], note)
    except Exception:
        pass

    # writer 3: the original template (last resort)
    text = template_explanation(packet)
    return _result(text, "rule-based template", find_unsupported(text, packet), note)


# ---------------------------------------------------------------------------
# 5. PROMPT 8: explain_day() and batch_explain()
#    backend chain:  config.EXPLAIN_BACKEND first, then config.EXPLAIN_FALLBACK_CHAIN, and ALWAYS the template last.
#    "local"  = our Ollama model      "claude" = Anthropic API (only if an API key exists)      "template" = rules
# ---------------------------------------------------------------------------
import os

_NAMES = {"local": "local model", "claude": "claude", "template": "rule-based template"}


def _api_key():
    return os.environ.get("ANTHROPIC_API_KEY") or _setting("ANTHROPIC_API_KEY", "") or ""


def ask_claude(packet):
    body = json.dumps({
        "model": _setting("CLAUDE_MODEL", "claude-sonnet-5-5"),
        "max_tokens": 400,
        "temperature": 0.2,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": packet_to_prompt(packet)}],
    }).encode("utf-8")
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
        "content-type": "application/json", "x-api-key": _api_key(), "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=_setting("LOCAL_TIMEOUT_SECONDS", 90)) as r:
        data = json.loads(r.read().decode("utf-8"))
    return "".join(b.get("text", "") for b in data.get("content", [])).strip()


def faithfulness_problems(text, packet):
    # the SAME checks as before, plus the validator's check_answer (format, length, accusing words, facts)
    problems = [p for p in strict_problems(text, packet)
                if not p.startswith("user id missing") and not p.startswith("forest is ")]
    if not _forest_wording_ok(text, packet):
        problems.append("the anomaly model's verdict is missing or wrong")
    problems += [p for p in find_unsupported(text, packet) if p not in problems]
    try:
        from validate_explanations import check_answer          # imported late: it imports this module
        problems += [p for p in check_answer(text, packet) if p not in problems]
    except ImportError:
        pass
    return problems


def _chain(backend=None):
    first = str(backend or _setting("EXPLAIN_BACKEND", "local")).strip().lower()
    chain = [first] if first in _NAMES else []
    for b in _setting("EXPLAIN_FALLBACK_CHAIN", ["local", "template"]):
        b = str(b).strip().lower()
        if b in _NAMES and b not in chain:
            chain.append(b)
    if "claude" not in chain and _api_key():
        chain.insert(max(chain.index("local") + 1, 0) if "local" in chain else 0, "claude")
    if "template" in chain:
        chain.remove("template")
    return chain + ["template"]


def explain_day(packet, backend=None):
    # -> {"explanation", "backend_used", "faithful", "parts", "note"}
    level = packet["flags"]["rule_level"]
    levels = tuple(_setting("LOCAL_MODEL_LEVELS", ("Medium", "High")))
    chain = _chain(backend)
    notes = []
    if level not in levels:
        chain = ["template"]
        notes.append("Low-risk day: rule-based text.")
    for step in chain:
        if step == "template":
            break
        try:
            if step == "local":
                if not local_model_ready():
                    notes.append("local model not running")
                    continue
                text = ask_local(packet)
            else:
                if not _api_key():
                    notes.append("no Claude API key")
                    continue
                text = ask_claude(packet)
        except Exception as e:                                   # server down, timeout, HTTP error
            notes.append(step + " failed (" + type(e).__name__ + ")")
            continue
        problems = faithfulness_problems(text, packet)
        if not problems:
            return {"explanation": text, "backend_used": _NAMES[step], "faithful": True,
                    "parts": split_parts(text), "note": "; ".join(notes)}
        notes.append(step + " answer failed the check (" + "; ".join(problems[:2]) + ")")
    r = explain_packet(packet, backend="template")
    return {"explanation": r["text"], "backend_used": _NAMES["template"], "faithful": bool(r["verified"]),
            "parts": r["parts"], "note": "; ".join(notes)}


def batch_explain(flagged_days_df, events_df, days_df, users_df=None, backend=None, limit=None):
    # flagged_days_df: rows with Username + Date (the flagged days).  events_df: all events.  days_df: day table.
    # Only the first config.MAX_EXPLAINED_EVENTS flagged days get an explanation.
    from src.evidence import build_packet
    cap = int(limit or _setting("MAX_EXPLAINED_EVENTS", 15))
    out = []
    for _, row in flagged_days_df.head(cap).iterrows():
        user, date = row["Username"], row["Date"]
        own = days_df[days_df["Username"] == user]
        hit = own[own["Date"] == date]
        if hit.empty:
            continue
        ev = events_df[(events_df["Username"] == user) & (events_df["Date"] == date)]
        packet = build_packet(user, date, hit.iloc[0], ev, own, users_df)
        r = explain_day(packet, backend)
        r.update(user=user, date=str(date))
        out.append(r)
    return out
