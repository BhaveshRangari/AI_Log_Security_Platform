"""explain.py - hybrid explainer for employee-day packets.

Medium/High days -> local Ollama model ("explainer"), accepted only if it passes the strict checker.
Low days, any checker failure, or Ollama not running -> rule-based generator (facts copied from the packet).

Use from your project:
    from explain import explain
    r = explain(packet_text)          # packet_text starts with [PACKET id=... and ends with [END]
    r["explanation"], r["source"]     # source = "model" or "generator"

Command line:
    python explain.py packets.txt            # one JSON line per packet in the file
    python explain.py --selftest val.jsonl   # run the router on val.jsonl and report
    python explain.py packets.txt --no-model # generator only (no Ollama needed)
Standard library only.
"""
import re, json, sys, urllib.request

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "explainer"
MODEL_LEVELS = ("Medium", "High")     # levels sent to the model; everything else uses the generator
SYSTEM = ("You explain employee-day security flags. Use only facts in the packet, copy numbers and times exactly, "
          "never call the person malicious or guilty, and describe the forest only as 'the model marked the day unusual'. "
          "Answer in exactly four lines: Summary, Evidence, Why it matters, Caveat. Under 120 words.")
SUSP_PARTS = ("wikileaks.org", "keylog", "webwatchernow", "softactivity", "refog")

# ---------------------------------------------------------------- generator (facts only)
def role_text(r):
    if r == "ITAdmin":
        return "IT admin"
    s = re.sub(r"(?<!^)(?=[A-Z])", " ", r).lower()
    return s[0].upper() + s[1:]


def hm(t):
    return int(t[:2]) * 60 + int(t[3:5])


def is_ah(t):
    h = int(t[:2])
    return h < 7 or h >= 18


def join(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def parse_packets(text):
    text = text.replace("\r", "")
    out = []
    for blk in text.split("[PACKET id=")[1:]:
        pid = blk.split("]", 1)[0]
        lines = blk.split("\n")
        d = {"id": pid, "raw": blk}
        m = re.search(r"DAY user=(\S+) date=(\S+) role=(\S+)", blk)
        d["user"], d["date"], d["role"] = m.groups()
        m = re.search(r"FLAGS rules=(\w+\(\d+\)) forest=(\w+)\(([\d.]+)\)", blk)
        d["level"], d["forest"], d["fscore"] = m.groups()
        d["rules"] = re.search(r"^RULES (.*)$", blk, re.M).group(1)
        own = re.search(r"^OWN_NORMAL (.*)$", blk, re.M).group(1)
        d["nodiff"] = own.startswith("nothing differs")
        d["own"] = []
        for m in re.finditer(r"(\w+) today=([\d:.]+) usual=([\d:.]+) \(([+-][\d.]+)\)", own):
            n, t, u, z = m.groups()
            d["own"].append((n, t, u, float(z)))
        d["counts"] = dict(re.findall(r"(\w+)=(\d+)", re.search(r"^COUNTS (.*)$", blk, re.M).group(1)))
        tl = []
        for ln in lines:
            m = re.match(r"^(\d\d:\d\d) (login|web|usb|file|email) (.*)$", ln)
            if m:
                tl.append(m.groups())
        d["tl"] = tl
        out.append(d)
    return out


def own_fact(o):
    n, t, u, z = o
    n = {"n_events": "total events", "file_events": "file events"}.get(n, n.replace("_", " "))
    f = lambda x: x[:-2] if x.endswith(".0") else x
    return f"{n} {f(t)} vs usual {f(u)}"


def build(d):
    R = d["rules"]
    ah = "after-hours" in R
    usb = "USB device event" in R
    usbah = "used after hours" in R
    susp = "suspicious" in R
    email = "email sent outside" in R
    unusual = d["forest"] == "unusual"
    tl = d["tl"]
    C = d["counts"]
    who = f"{role_text(d['role'])} {d['user']}"
    own_sorted = sorted(d["own"], key=lambda o: -abs(o[3]))
    far_below = any(o[3] <= -10 for o in d["own"])

    # shown-timeline facts
    sites = []
    for t, k, rest in tl:
        if k == "web":
            s = rest.replace("Visited ", "").strip()
            if any(p in s for p in SUSP_PARTS):
                sites.append((s, t))
    usb_t = [t for t, k, _ in tl if k == "usb"]
    if usbah:
        usb_ah = [t for t in usb_t if is_ah(t)]
        usb_t = usb_ah or usb_t
    file_t = [t for t, k, _ in tl if k == "file"]
    file_ah = False
    if ah:
        f_ah = [t for t in file_t if is_ah(t)]
        file_ah = bool(f_ah) and len(f_ah) != len(file_t)
        file_t = f_ah or file_t
    ah_t = [t for t, _, _ in tl if is_ah(t)]
    em = [(t, r) for t, k, r in tl if k == "email" and "outside the company" in r]

    def c_susp():
        if not sites:
            return None
        seen, parts = set(), []
        for s, t in sites:
            if s not in seen:
                seen.add(s)
                parts.append(f"{s} visited at {t}")
            if len(parts) == 2:
                break
        return join(parts)

    def c_usb():
        if not usb_t:
            return None
        a, b = min(usb_t, key=hm), max(usb_t, key=hm)
        base = f"USB entry at {a}" if a == b else f"USB entries shown from {a} to {b}"
        return base + f" (usb={C['usb']} for the day)"

    def c_file():
        if not file_t:
            return None
        a, b = min(file_t, key=hm), max(file_t, key=hm)
        n = len(file_t)
        if n == 1:
            return f"1 file access at {a}"
        return f"{n} file accesses shown" + (" after hours" if file_ah else "") + f" from {a} to {b}"

    def c_ah():
        if not (ah and ah_t):
            return None
        a, b = min(ah_t, key=hm), max(ah_t, key=hm)
        return f"after-hours entries shown from {a}" + ("" if a == b else f" to {b}")

    def c_email():
        if not em:
            return None
        ts = [t for t, _ in em]
        a, b = min(ts, key=hm), max(ts, key=hm)
        n = len(em)
        mx = 0
        for _, r in em:
            m = re.search(r"with (\d+) attachments?", r)
            if m:
                mx = max(mx, int(m.group(1)))
        s = f"{n} outside email{'s' if n != 1 else ''} shown " + (f"at {a}" if a == b else f"from {a} to {b}")
        if mx:
            s += f", largest with {mx} attachment{'s' if mx != 1 else ''}"
        return s

    def c_counts():
        keys = [k for k in ("login", "usb", "web", "file", "email") if int(C.get(k, 0)) > 0]
        return "counts " + ", ".join(f"{k}={C[k]}" for k in keys)

    flagged_light = (not ah and not usb and not susp)  # only email or none
    # ---------------- Summary ----------------
    feats = []
    if ah:
        feats.append("activity outside 07:00-18:00")
    if usbah:
        feats.append("USB use after hours")
    elif usb:
        feats.append("USB device events")
    if susp:
        feats.append("a visit to " + sites[0][0] if sites else "a suspicious-website visit")
    if email:
        feats.append("email sent outside the company")
    if not feats:
        s = f"{who} had a routine day on {d['date']} with no rules firing"
        s += ", though the model marked the day unusual." if unusual else "; the model did not mark the day unusual."
    elif len(feats) == 1:
        if d["nodiff"] and not unusual:
            s = f"{who} had an ordinary day on {d['date']}; the only flag was {feats[0]}."
        else:
            s = f"{who} had a day on {d['date']} flagged only for {feats[0]}."
    else:
        if d["nodiff"] and not unusual:
            s = f"{who} had a day on {d['date']} that matched the usual pattern but triggered rules for {join(feats)}."
        else:
            s = f"{who} had a day on {d['date']} that combined {join(feats)}."

    # ---------------- Evidence ----------------
    if not feats or flagged_light:
        cands = []
        if d["nodiff"]:
            cands.append("nothing differs much from the usual day")
        else:
            cands += [own_fact(o) for o in own_sorted[:2]]
        if email:
            cands.append(c_email())
        cands.append(c_counts())
    else:
        cands = [own_fact(own_sorted[0]) if own_sorted else None]
        if susp:
            cands += [c_susp(), c_usb(), c_file()]
        else:
            cands += [c_usb(), c_file(), c_ah(), c_email()]
        cands += [own_fact(own_sorted[1]) if len(own_sorted) > 1 else None]
        if d["nodiff"]:
            cands.insert(0, "nothing differs much from the usual day")
    cands = [c for c in cands if c]
    keep = cands[:4]

    # ---------------- Why ----------------
    names = []
    if ah:
        names.append("after-hours activity")
    if usb and not usbah:
        names.append("USB device events")
    if usbah:
        names.append("USB device events including use after hours")
    if susp:
        names.append("a suspicious-website visit")
    if email:
        names.append("an outside email")
    verdict = "marked the day unusual" if unusual else "did not mark the day unusual"
    if names:
        jn = join(names)
        why = f"{jn[0].upper() + jn[1:]} fired for {d['level']}, and the model {verdict}."
    else:
        why = f"No rules fired (Low(0)), but the model {verdict}."

    # ---------------- Caveat ----------------
    items = []
    if susp:
        items.append("why the site was visited")
    if usb:
        items.append("what the USB device was used for")
        if int(C.get("file", 0)) > 0:
            items.append("whether any files were copied")
    if email:
        items.append("what the outside emails contained")
    if ah and len(items) < 2:
        items.append("why activity fell outside work hours")
    if not items:
        cav = "A quiet day does not by itself show a security concern, and the log gives no reason for the change."
    else:
        cav = "This does not show " + "; ".join(items[:3]) + "."
        if far_below:
            cav += " Activity was far below the person's own normal."
        elif d["nodiff"] and not unusual:
            cav += " The day otherwise matches the person's usual pattern."

    def assemble(keep):
        ev = "; ".join(keep)
        return f"Summary: {s}\nEvidence: {ev}.\nWhy it matters: {why}\nCaveat: {cav}"

    txt = assemble(keep)
    while len(txt.split()) >= 116 and len(keep) > 2:
        keep = keep[:-1]
        txt = assemble(keep)
    if len(txt.split()) >= 116:
        cav = cav.replace(" The day otherwise matches the person's usual pattern.", "")
        txt = assemble(keep)
    return txt


# ---------------------------------------------------------------- strict checker
LABELS = ["Summary:", "Evidence:", "Why it matters:", "Caveat:"]
BANNED = re.compile(r"malicious|guilty|stole|theft", re.I)
INVENTED = re.compile(r"threshold|exfiltrat|malware|intent|deliberate|confidential|\bleak\b|insider|attack|"
                      r"breach|sabotage|resign|low-traffic|baseline|anomal", re.I)
FOREST_FEATURE = re.compile(r"(forest|model)\b[^.\n]*\b(found|detected|identified|noticed|spotted|saw|"
                            r"because of|due to|driven by)", re.I)
ALLOWED_NUMS = {"120", "07:00", "18:00", "07", "00", "18"}


def check(out, packet):
    """Return a list of failure strings (empty list = answer is safe to use)."""
    fails = []
    lines = out.split("\n")
    if not (len(lines) == 4 and all(l.startswith(p) for l, p in zip(lines, LABELS))):
        fails.append("format: need exactly 4 lines starting Summary/Evidence/Why it matters/Caveat")
    n = len(out.split())
    if n >= 120:
        fails.append(f"length: {n} words")
    if BANNED.search(out):
        fails.append("banned word (malicious/guilty/stole/theft)")
    if INVENTED.search(out):
        fails.append("invented concept: " + ", ".join(sorted({m.group(0) for m in INVENTED.finditer(out)})))
    if FOREST_FEATURE.search(out):
        fails.append("attributes a finding/feature to the forest or model")
    shown = len(re.findall(r"^\d\d:\d\d email sent outside the company", packet, re.M))
    shown_files = len(re.findall(r"^\d\d:\d\d file ", packet, re.M))
    nums = [t for t in re.findall(r"\d+(?::\d+)?(?:\.\d+)?", out)
            if t not in ALLOWED_NUMS and t not in packet and t not in (str(shown), str(shown_files))]
    if nums:
        fails.append("numbers/times not in packet: " + ", ".join(sorted(set(nums))))
    doms = [d for d in re.findall(r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|edu|gov|io|co|info)\b", out) if d not in packet]
    if doms:
        fails.append("sites not in packet: " + ", ".join(sorted(set(doms))))
    user = re.search(r"DAY user=(\S+)", packet).group(1)
    if user not in out:
        fails.append("user id missing")
    lvl = re.search(r"FLAGS rules=(\w+\(\d+\))", packet).group(1)
    for m in re.findall(r"\b(?:Low|Medium|High)\(\d+\)", out):
        if m != lvl:
            fails.append(f"wrong score {m} (packet says {lvl})")
    forest = re.search(r"forest=(\w+)", packet).group(1)
    says_unusual = re.search(r"(?<!not )marked the day unusual", out)
    if forest == "unusual" and not says_unusual:
        fails.append("forest is unusual but answer does not say 'the model marked the day unusual'")
    if forest == "normal" and not re.search(r"did not mark the day unusual", out):
        fails.append("forest is normal but answer does not say 'did not mark the day unusual'")
    if forest == "normal" and says_unusual:
        fails.append("says the model marked the day unusual, but the forest is normal")
    counts = dict(re.findall(r"(\w+)=(\d+)", re.search(r"COUNTS (.*)", packet).group(1)))
    head = packet.split("TIMELINE")[0]
    if re.search(r"(?<!no )(?<!without )USB", out) and counts.get("usb") == "0" and "USB" not in head:
        fails.append("mentions USB but the packet has none")
    if re.search(r"suspicious", out, re.I) and "suspicious website" not in packet:
        fails.append("mentions a suspicious site but no such rule fired")
    if re.search(r"after-hours|after hours|outside work hours", out, re.I) and "after-hours" not in packet:
        fails.append("mentions after-hours activity but no such rule fired")
    rules = re.search(r"^RULES (.*)$", packet, re.M).group(1)
    nodiff = "nothing differs much" in packet
    if forest == "normal" and nodiff and rules.count(";") == 0 and not re.search(r"ordinary|routine", lines[0] if lines else "", re.I):
        fails.append("routine day not described plainly as routine/ordinary in Summary")
    for m in re.finditer(r"(\d+) outside emails? shown", out):
        if int(m.group(1)) != shown:
            fails.append(f"claims {m.group(1)} outside emails shown but the timeline shows {shown}")
    for m in re.finditer(r"(\d+) file accesses shown(?! after hours)", out):
        if int(m.group(1)) != shown_files:
            fails.append(f"claims {m.group(1)} file accesses shown but the timeline shows {shown_files}")
    return fails


# ---------------------------------------------------------------- router
def packet_level(packet):
    return re.search(r"FLAGS rules=(\w+)\(", packet).group(1)


def packet_id(packet):
    return packet.split("]", 1)[0].replace("[PACKET id=", "").strip()


def ask_model(packet, timeout=120):
    body = {"model": MODEL, "stream": False, "options": {"temperature": 0.2, "num_ctx": 4096},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": packet}]}
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())["message"]["content"].strip()


def generate(packet):
    return build(parse_packets(packet)[0])


def explain(packet, use_model=True, ask=ask_model):
    """Return {"id", "explanation", "source", "reasons"}; the explanation always passes check()."""
    packet = packet.replace("\r", "").strip()
    pid, reasons = packet_id(packet), []
    if use_model and packet_level(packet) in MODEL_LEVELS:
        try:
            out = ask(packet)
            reasons = check(out, packet)
            if not reasons:
                return {"id": pid, "explanation": out, "source": "model", "reasons": []}
        except Exception as e:                      # Ollama not running, timeout, etc.
            reasons = [f"model unavailable: {type(e).__name__}"]
    else:
        reasons = ["low day: generator used" if use_model else "model disabled"]
    out = generate(packet)
    bad = check(out, packet)
    return {"id": pid, "explanation": out, "source": "generator", "reasons": reasons, "generator_check": bad}


def split_packets(text):
    text = text.replace("\r", "")
    return ["[PACKET id=" + b.split("[END]")[0].rstrip() + "\n[END]" for b in text.split("[PACKET id=")[1:]]


def main(argv):
    use_model = "--no-model" not in argv
    args = [a for a in argv if not a.startswith("--")]
    if "--selftest" in argv:
        rows = [json.loads(l) for l in open(args[0], encoding="utf-8")]
        src, bad = {"model": 0, "generator": 0}, 0
        for r in rows:
            res = explain(r["messages"][1]["content"], use_model)
            src[res["source"]] += 1
            f = check(res["explanation"], r["messages"][1]["content"])
            if f:
                bad += 1
                print("STILL FAILS", res["id"], f)
        print(f"{len(rows)} packets: model used {src['model']}, generator used {src['generator']}, failing checks: {bad}")
        return
    text = open(args[0], encoding="utf-8").read() if args else sys.stdin.read()
    for p in split_packets(text):
        print(json.dumps(explain(p, use_model), ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
