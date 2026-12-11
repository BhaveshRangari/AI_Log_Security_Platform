# hybrid_explainer.py  --  the rule-based writer and the strict checker used by src/explain.py
#
# Two jobs, both working on the PACKET TEXT (the text block the model reads, see packet_text()):
#   generate(text)       writes the four-part explanation using only facts that appear in the packet
#   check(answer, text)  returns a list of problems in an answer (empty list = safe to show)
#
# The checker catches: wrong format, 120 words or more, banned words, invented ideas ("threshold"),
# numbers / clock times / websites / employee IDs / scores that are not in the packet, a forest verdict
# that contradicts the packet, wrong "N outside emails / file accesses shown" counts, and topics that
# did not fire (USB, suspicious site, after-hours).
import re
import random

SUSP_PARTS = ("wikileaks.org", "keylog", "webwatchernow", "softactivity", "refog")

# the system prompt the local model was fine-tuned with (src/explain.py sends exactly this)
TRAINED_SYSTEM_PROMPT = (
    "You explain employee-day security flags. Use only facts in the packet, copy numbers and times exactly, "
    "never call the person malicious or guilty, and describe the forest only as 'the model marked the day unusual'. "
    "Answer in exactly four lines: Summary, Evidence, Why it matters, Caveat. Under 120 words.")


def packet_text(prompt, user, date):
    """The exact text shape the model was trained on: [PACKET id=...] + packet_to_prompt(...) + [END]."""
    return "[PACKET id=" + str(user) + "_" + str(date).replace("-", "") + "]\n" + prompt + "\n[END]"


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
    who = d["user"] if d["role"].lower() == "unknown" else f"{role_text(d['role'])} {d['user']}"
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


# ---- varied fact-only writer (v2): skips own-normal facts about after-hours when no after-hours rule fired
def build2(d):
    rng=random.Random(d['id'])
    pick=lambda opts: opts[rng.randrange(len(opts))]
    R=d['rules']; ah='after-hours' in R; usb='USB device event' in R; usbah='used after hours' in R
    susp='suspicious' in R; email='email sent outside' in R
    unusual=d['forest']=='unusual'; tl=d['tl']; C=d['counts']; nodiff=d['nodiff']
    who=d['user'] if d['role'].lower()=='unknown' else f"{role_text(d['role'])} {d['user']}"
    own=sorted([o for o in d['own'] if ah or o[0]!='after_hours_events'],key=lambda o:-abs(o[3]))
    far_below=any(o[3]<=-10 for o in d['own'])
    hist=re.search(r"only (\d+) other days of history", d['raw'])
    sites=[]
    for t,k,rest in tl:
        if k=='web':
            s=rest.replace('Visited ','').strip()
            if any(p in s for p in SUSP_PARTS): sites.append((s,t))
    usb_t=[t for t,k,_ in tl if k=='usb']
    if usbah: usb_t=[t for t in usb_t if is_ah(t)] or usb_t
    file_t=[t for t,k,_ in tl if k=='file']; file_ah=False
    if ah:
        f=[t for t in file_t if is_ah(t)]; file_ah=bool(f) and len(f)!=len(file_t); file_t=f or file_t
    ah_t=[t for t,_,_ in tl if is_ah(t)]
    em=[(t,r) for t,k,r in tl if k=='email' and 'outside the company' in r]
    def f0(x): return x[:-2] if x.endswith('.0') else x
    def ownf(o):
        n,t,u,z=o
        n={'n_events':'total events','file_events':'file events','last_hour':'last activity time'}.get(n,n.replace('_',' '))
        if n=='last activity time': return pick([f"last activity time {f0(t)} vs usual {f0(u)}",f"last activity at {f0(t)}, usual {f0(u)}"])
        return pick([f"{n} {f0(t)} vs usual {f0(u)}",f"{n} were {f0(t)} against a usual {f0(u)}",f"{f0(t)} {n} today, usual {f0(u)}"])
    def e_susp():
        if not sites: return None
        seen=[];p=[]
        for s,t in sites:
            if s not in seen:
                seen.append(s); p.append(pick([f"{s} visited at {t}",f"visit to {s} at {t}"]))
            if len(p)==2: break
        return join(p)
    def e_usb():
        if not usb_t: return None
        a,b=min(usb_t,key=hm),max(usb_t,key=hm)
        base=(f"USB entry at {a}" if a==b else pick([f"USB entries shown from {a} to {b}",f"USB activity between {a} and {b}"]))
        return base+f" (usb={C['usb']} for the day)"
    def e_file():
        if not file_t: return None
        a,b=min(file_t,key=hm),max(file_t,key=hm); n=len(file_t)
        if n==1 or a==b: return f"{n} file access{'es' if n!=1 else ''} at {a}"
        return f"{n} file accesses shown"+(" after hours" if file_ah else "")+f" from {a} to {b}"
    def e_ah():
        if not (ah and ah_t): return None
        a,b=min(ah_t,key=hm),max(ah_t,key=hm)
        return f"after-hours entries shown from {a}"+("" if a==b else f" to {b}")
    def e_email():
        if not em: return None
        ts=[t for t,_ in em]; a,b=min(ts,key=hm),max(ts,key=hm); n=len(em); mx=0
        for _,r in em:
            m=re.search(r"with (\d+) attachments?",r)
            if m: mx=max(mx,int(m.group(1)))
        s=f"{n} outside email{'s' if n!=1 else ''} shown "+(f"at {a}" if a==b else f"from {a} to {b}")
        if mx: s+=f", largest with {mx} attachment{'s' if mx!=1 else ''}"
        return s
    def e_counts():
        keys=[k for k in ('login','usb','web','file','email') if int(C.get(k,0))>0]
        return pick(["counts ","day counts "])+", ".join(f"{k}={C[k]}" for k in keys)
    def e_nodiff():
        return pick(["nothing differs much from the usual day","the comparison with his usual day shows nothing differing much","own-normal check: nothing differs much"])
    def e_hist():
        return f"only {hist.group(1)} other days of history, so the comparison is not reliable"
    feats=[]
    if ah: feats.append('activity outside 07:00-18:00')
    if usbah: feats.append('USB use after hours')
    elif usb: feats.append('USB device events')
    if susp: feats.append('a visit to '+sites[0][0] if sites else 'a suspicious-website visit')
    if email: feats.append('email sent outside the company')
    vtxt='the model marked the day unusual' if unusual else 'the model did not mark the day unusual'
    date=d['date']
    if not feats:
        s=pick([f"{who} had a routine day on {date} with no rules firing; {vtxt}.",
                f"On {date} {who} had nothing flagged by the rules, and {vtxt}.",
                f"{who}'s {date} was a quiet day with no rules firing; {vtxt}."]) if True else ''
        if not unusual:
            s=pick([f"{who} had a routine day on {date}; no rules fired and {vtxt}.",
                    f"Routine day for {who} on {date}: no rules fired and {vtxt}.",
                    f"{who}'s {date} was an ordinary day with no rules firing; {vtxt}."])
    elif len(feats)==1:
        f1=feats[0]
        if nodiff and not unusual:
            s=pick([f"{who} had an ordinary day on {date}; the only flag was {f1}.",
                    f"On {date} {who} had a routine day, with {f1} as the only flag.",
                    f"Routine day for {who} on {date} apart from {f1}."])
        else:
            s=pick([f"{who} had a day on {date} flagged only for {f1}.",
                    f"On {date} the only rule that fired for {who} was {f1}.",
                    f"{who}'s {date} drew a single flag: {f1}."])
    else:
        if nodiff and not unusual:
            s=pick([f"{who} had a day on {date} that matched the usual pattern but triggered rules for {join(feats)}.",
                    f"On {date} {who}'s day looked like the usual pattern, yet rules fired for {join(feats)}."])
        else:
            s=pick([f"{who} had a day on {date} that combined {join(feats)}.",
                    f"On {date} several rules fired for {who}: {join(feats)}.",
                    f"{who}'s {date} brought together {join(feats)}."])
    light=(not ah and not usb and not susp)
    cands=[]
    if not feats or light:
        if nodiff: cands.append(e_nodiff())
        elif hist and not d['own']: cands.append(e_hist())
        else: cands+=[ownf(o) for o in own[:2]]
        if email: cands.append(e_email())
        cands.append(e_counts())
        if not nodiff and hist and d['own']: cands.append(e_hist())
    else:
        first=[ownf(own[0])] if own else ([e_hist()] if hist else [])
        if nodiff: first=[e_nodiff()]
        body=[e_susp(),e_usb(),e_file()] if susp else [e_usb(),e_file(),e_ah(),e_email()]
        body=[b for b in body if b]
        if susp and email: body.append(e_email())
        tail=[ownf(own[1])] if len(own)>1 and not nodiff else []
        if rng.random()<0.5: cands=first+body+tail
        else: cands=body[:1]+first+body[1:]+tail
    cands=[c for c in cands if c]; keep=cands[:4]
    names=[]
    if ah: names.append('after-hours activity')
    if usb and not usbah: names.append('USB device events')
    if usbah: names.append('USB device events including use after hours')
    if susp: names.append('a suspicious-website visit')
    if email: names.append('an outside email')
    lv=d['level']
    verdict='marked the day unusual' if unusual else 'did not mark the day unusual'
    if names:
        jn=join(names)
        why=pick([f"{jn[0].upper()+jn[1:]} fired for {lv}, and the model {verdict}.",
                  f"The rules scored the day {lv} because of {jn}, while the model {verdict}.",
                  f"The {lv} score comes from {jn}; the model {verdict}."])
    else:
        why=pick([f"No rules fired (Low(0)), but the model {verdict}.",
                  f"The rules scored the day Low(0), and the model {verdict}."])
        if not unusual:
            why=pick([f"No rules fired (Low(0)) and the model {verdict}, so nothing points to a concern.",
                      f"The rules scored the day Low(0) and the model {verdict}."])
    items=[]
    if susp: items.append('why the site was visited')
    if usb:
        items.append('what the USB device was used for')
        if int(C.get('file',0))>0: items.append('whether any files were copied')
    if email: items.append('what the outside emails contained')
    if ah and len(items)<2: items.append('why activity fell outside work hours')
    if not items:
        cav=pick(["A quiet day does not by itself show a security concern, and the log gives no reason for the change.",
                  "This does not show any problem; ordinary days can look different from the usual one without a reason in the log.",
                  "This does not show a concern, and the log gives no explanation for how the day differs."]) if unusual else \
            pick(["This does not show a concern in either direction beyond what the log lists; it is only a summary of one day.",
                  "This does not show anything beyond a normal day, and the log cannot say what the person was working on."])
    else:
        lead=pick(["This does not show ","The log does not show ","Nothing here shows "])
        cav=lead+"; ".join(items[:3])+"."
        if far_below: cav+=" Activity was far below the person's own normal."
        elif nodiff and not unusual: cav+=pick([" The day otherwise matches the person's usual pattern."," Apart from this, the day looks usual."])
    def asm(k): return f"Summary: {s}\nEvidence: {'; '.join(k)}.\nWhy it matters: {why}\nCaveat: {cav}"
    txt=asm(keep)
    while len(txt.split())>=116 and len(keep)>2:
        keep=keep[:-1]; txt=asm(keep)
    if len(txt.split())>=116:
        cav=cav.replace(" The day otherwise matches the person's usual pattern.","").replace(" Apart from this, the day looks usual.",""); txt=asm(keep)
    return txt


def generate(text):
    """Rule-based explanation from the packet text (v2 writer; falls back to the v1 writer if v2 fails its checks)."""
    d = parse_packets(text)[0]
    out = build2(d)
    if check(out, text):
        out = build(d)
    return out
