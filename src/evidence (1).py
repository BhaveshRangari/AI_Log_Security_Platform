# evidence.py  (explanation layer, step 1)  --  turn ONE flagged employee-day into an "evidence packet"
#
# The explainer model never sees raw logs. It sees a small, fixed-shape packet of FACTS about one
# employee on one day. Everything the model may say must be found in this packet.
#
#     from src.evidence import build_packet, packet_to_prompt
#
# Run the built-in test from the project folder (NOT from inside src):
#     python -m src.evidence
#     python -m src.evidence --user LAP0338 --date 2010-09-14
#
# IMPORTANT RULES
#   * No ground-truth / label information ever goes into a packet (no "insider", no scenario).
#     The packet describes behaviour only. The answer key is not read anywhere in this file.
#   * The Isolation Forest cannot say WHICH number made a day unusual, so the packet never claims that.
#     The "deviations" list shows how far today is from the person's OWN usual day (see below).

import re
from collections import Counter

import numpy as np
import pandas as pd

import config
from src.risk_ml import LEVEL_NUMBER, PERSONAL_SOURCE

MAX_TIMELINE_LINES = 25          # the small model has a short memory: keep the timeline short
TOP_DEVIATIONS = 3               # how many "different from his own normal" numbers to show
MIN_DEVIATION = 1.0              # |vs_self| below this = "an ordinary day for him", not listed
MAX_REASONS = 8
MAX_TEXT = 60                    # longest website / file name shown in a timeline line

# if any of these words is ever used as a key in a packet, we stop: it would be a label leak
FORBIDDEN_KEYS = {"is_insider", "insider", "scenario", "positive", "malicious", "label", "ground_truth", "answer"}

# when the timeline is too long and we must drop events, we keep the more telling sources first
SOURCE_PRIORITY = {"usb": 0, "email": 1, "file": 2, "login": 3, "web": 4}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _py(value):
    # numpy numbers -> normal Python numbers (so the packet can be saved as JSON)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _clean(text):
    # one line, no odd characters, not too long
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text[:MAX_TEXT]


def _external_domains(details):
    # pulls the domains of e-mail addresses out of the Details text, keeps only OUTSIDE ones
    domain = config.COMPANY_EMAIL_DOMAIN.lower()
    found = re.findall(r"[\w.+\-]+@([\w.\-]+)", str(details))
    outside = []
    for d in found:
        d = d.lower().rstrip(".")
        if d != domain and not d.endswith("." + domain) and d not in outside:
            outside.append(d)
    return outside


def _attachment_count(details):
    # "... | attachments: 3 (29496 bytes)"  ->  3   (None if the text has no such part)
    m = re.search(r"attachments:\s*(\d+)", str(details))
    return int(m.group(1)) if m else None


def _hhmm(hours):
    # 0.3 -> "00:18"  (the day table stores hours as decimals; small models read clock times better)
    total = int(round(float(hours) * 60))
    return format(total // 60, "02d") + ":" + format(total % 60, "02d")


def _role_of(user, users_df):
    # role from data/demo/users.csv, or None
    if users_df is None or len(users_df) == 0 or "user" not in users_df.columns or "role" not in users_df.columns:
        return None
    hit = users_df[users_df["user"].astype(str).str.strip().str.upper() == str(user).strip().upper()]
    if hit.empty or pd.isna(hit["role"].iloc[0]):
        return None
    return _clean(hit["role"].iloc[0])


def _timeline_line(row):
    # one event -> one short text line, e.g. "22:31 usb Connect PC-441"
    hm = row["Timestamp"].strftime("%H:%M")
    source = str(row["Source"])
    event_type = str(row["Event_Type"])
    pc = str(row.get("PC", "")).strip()

    if source in ("login", "usb"):
        return (hm + " " + source + " " + event_type + " " + pc).strip()
    if source == "web":
        return hm + " web " + _clean(row["Details"])
    if source == "file":
        return hm + " file " + _clean(row["Details"])
    if source == "email":
        if bool(row.get("External", False)):
            domains = _external_domains(row["Details"])
            if domains:
                line = hm + " email sent outside the company to " + ",".join(domains[:2])
            else:
                # the log text shows only the "to" list; the outside address may be in cc/bcc
                line = hm + " email sent outside the company (outside recipient not shown in the log text)"
            n_att = _attachment_count(row["Details"])
            if n_att:
                line += " with " + str(n_att) + (" attachment" if n_att == 1 else " attachments")
            return line
        return hm + " email sent inside the company"
    return hm + " " + source + " " + _clean(row["Details"])


def _choose_timeline(events):
    # keep at most MAX_TIMELINE_LINES events: the first, the last, then the riskiest ones.
    # returns (list of text lines in time order, number of events left out)
    ev = events.sort_values("Timestamp", kind="stable").reset_index(drop=True)
    n = len(ev)
    if n <= MAX_TIMELINE_LINES:
        keep = list(range(n))
    else:
        keep = {0, n - 1}
        # every rule that fired gets at least one example event in the timeline, so the explanation
        # never has to mention a rule whose evidence the model cannot see
        if "Risk_Reasons" in ev.columns:
            seen = set()
            for i, text in ev["Risk_Reasons"].fillna("").astype(str).items():
                for piece in text.split("; "):
                    piece = piece.strip()
                    if piece and piece not in seen:
                        seen.add(piece)
                        keep.add(int(i))
        score = ev["Risk_Score"] if "Risk_Score" in ev.columns else pd.Series(0, index=ev.index)
        order = pd.DataFrame({
            "i": ev.index,
            "score": -score.to_numpy(),
            "prio": ev["Source"].astype(str).map(SOURCE_PRIORITY).fillna(9).to_numpy(),
        }).sort_values(["score", "prio", "i"])
        for i in order["i"]:
            if len(keep) >= MAX_TIMELINE_LINES:
                break
            keep.add(int(i))
        keep = sorted(keep)
    lines = [_timeline_line(ev.loc[i]) for i in keep]
    return lines, n - len(keep)


def _check_no_labels(obj, path="packet"):
    # stops the program if a label-like key ever sneaks into a packet
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in FORBIDDEN_KEYS:
                raise ValueError("Label leak: the key '" + str(key) + "' must never be in an evidence packet (" + path + ").")
            _check_no_labels(value, path + "." + str(key))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            _check_no_labels(value, path + "[" + str(i) + "]")


# ---------------------------------------------------------------------------
# the main function
# ---------------------------------------------------------------------------
def build_packet(user, date, day_row, events_df, own_days_df, users_df=None):
    # user        : employee ID, e.g. "LAP0338"
    # date        : the day (anything pandas understands)
    # day_row     : ONE row of the day table AFTER predict_isolation_forest (has ml_anomaly, ml_score, ...)
    # events_df   : this employee's events on that date AFTER score_rules (Risk_Score, Risk_Level, Risk_Reasons)
    # own_days_df : the same employee's rows of the day table (used for his own usual day)
    # users_df    : data/demo/users.csv (optional, only for the role)
    date = pd.Timestamp(date).normalize()
    user = str(user).strip().upper()

    # keep only this day's events (harmless if the caller already did)
    ev = events_df
    if ev is not None and len(ev) > 0:
        ev = ev[ev["Timestamp"].dt.normalize() == date]
    if ev is None or len(ev) == 0:
        raise ValueError("No events for " + user + " on " + str(date.date()) + " - nothing to explain.")

    # ---- flags: what the two detectors said ------------------------------
    levels = ev["Risk_Level"].astype(str).map(LEVEL_NUMBER)
    top_level = [name for name, number in LEVEL_NUMBER.items() if number == int(levels.max())][0]
    rule_score = int(ev["Risk_Score"].max())

    reasons = []
    if "Risk_Reasons" in ev.columns:
        for text in ev["Risk_Reasons"].fillna("").astype(str):
            for piece in text.split("; "):
                piece = piece.strip()
                if piece and piece not in reasons:
                    reasons.append(piece)

    forest_anomaly = bool(day_row.get("ml_anomaly", False) == True)    # noqa: E712  (also handles NaN)
    forest_score = float(day_row.get("ml_score", 0.0) or 0.0)

    # confidence: exactly like combine_scores (signal 1 = rules High, signal 2 = forest unusual)
    signals = int(levels.max() >= LEVEL_NUMBER["High"]) + int(forest_anomaly)
    confidence = "High" if signals >= 2 else ("Medium" if signals == 1 else "Low")

    # ---- deviations from the person's OWN normal --------------------------
    # NOTE: these numbers show how far today is from THIS employee's own usual day. They are NOT the
    # Isolation Forest's reasoning: a forest has no per-feature explanation. The explainer must present
    # them as context only.
    others = own_days_df
    if others is not None and len(others) > 0 and "Date" in others.columns:
        others = others[pd.to_datetime(others["Date"]).dt.normalize() != date]
    baseline_days = 0 if others is None else int(len(others))

    deviations = []
    for name in PERSONAL_SOURCE:
        vs = day_row.get(name + "_vs_self", np.nan)
        if pd.isna(vs) or abs(float(vs)) < MIN_DEVIATION:
            continue
        usual = float(others[name].median()) if baseline_days > 0 and name in others.columns else None
        deviations.append({
            "name": name,
            "today": round(float(_py(day_row.get(name, 0))), 2),
            "own_median": None if usual is None else round(usual, 2),
            "vs_self": round(float(vs), 2),
        })
    deviations.sort(key=lambda d: abs(d["vs_self"]), reverse=True)
    deviations = deviations[:TOP_DEVIATIONS]

    # ---- timeline and counts ---------------------------------------------
    timeline, omitted = _choose_timeline(ev)
    source_counts = ev["Source"].astype(str).value_counts()
    counts = {source: int(source_counts.get(source, 0)) for source in config.LOG_FILES}

    packet = {
        "user": user,
        "date": date.strftime("%Y-%m-%d"),
        "role": _role_of(user, users_df),
        "flags": {
            "rule_level": top_level,
            "rule_score": rule_score,
            "rule_reasons": reasons[:MAX_REASONS],
            "forest_anomaly": forest_anomaly,
            "forest_score": round(forest_score, 4),
            "confidence": confidence,
        },
        "own_baseline_days": baseline_days,
        "deviations": deviations,
        "timeline": timeline,
        "omitted": int(omitted),
        "counts": counts,
    }
    _check_no_labels(packet)
    return packet


def packet_to_prompt(packet):
    # compact text for the model (far fewer tokens than pretty JSON)
    f = packet["flags"]
    lines = ["DAY user=" + packet["user"] + " date=" + packet["date"] + " role=" + str(packet.get("role") or "unknown")]
    lines.append("FLAGS rules=" + f["rule_level"] + "(" + str(f["rule_score"]) + ") forest="
                 + ("unusual" if f["forest_anomaly"] else "normal") + "(" + format(f["forest_score"], ".4f")
                 + ") confidence=" + f["confidence"])
    lines.append("RULES " + ("; ".join(f["rule_reasons"]) if f["rule_reasons"] else "none"))

    if packet.get("own_baseline_days", 0) < 10:
        lines.append("OWN_NORMAL not reliable (only " + str(packet.get("own_baseline_days", 0)) + " other days of history)")
    elif packet["deviations"]:
        parts = []
        for d in packet["deviations"]:
            sign = "+" if d["vs_self"] >= 0 else ""
            if d["name"] in ("first_hour", "last_hour") and d["own_median"] is not None:
                today, usual = _hhmm(d["today"]), _hhmm(d["own_median"])      # show clock times, not decimals
            else:
                today, usual = str(d["today"]), str(d["own_median"])
            parts.append(d["name"] + " today=" + today + " usual=" + usual + " (" + sign + str(d["vs_self"]) + ")")
        lines.append("OWN_NORMAL " + "; ".join(parts))
    else:
        lines.append("OWN_NORMAL nothing differs much from his usual day")

    lines.append("COUNTS " + " ".join(k + "=" + str(v) for k, v in packet["counts"].items()))
    lines.append("TIMELINE" + (" (" + str(packet["omitted"]) + " more events not shown)" if packet["omitted"] else ""))
    lines.extend(packet["timeline"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# test: python -m src.evidence   (builds one packet for a real flagged day)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from src.ingest import load_demo_logs
    from src.population import load_or_build_day_table
    from src.risk_ml import predict_isolation_forest, score_rules

    ap = argparse.ArgumentParser()
    ap.add_argument("--user", help="employee ID (default: first day flagged by BOTH rules High and the forest)")
    ap.add_argument("--date", help="day, e.g. 2010-09-14")
    args = ap.parse_args()

    table = load_or_build_day_table()
    table["Username"] = table["Username"].astype(str)
    table["Date"] = pd.to_datetime(table["Date"]).dt.normalize()
    days = predict_isolation_forest(table)

    if args.user and args.date:
        pick = days[(days["Username"] == args.user.upper()) & (days["Date"] == pd.Timestamp(args.date))]
    else:
        pick = days[days["rule_high"].fillna(False).astype(bool) & days["ml_anomaly"]]
    if pick.empty:
        raise SystemExit("No matching day found in the day table.")
    row = pick.iloc[0]
    user, date = row["Username"], row["Date"]

    logs = load_demo_logs(users=[user])
    parts = [t for t in logs.values() if t is not None and len(t) > 0]
    events = score_rules(pd.concat(parts, ignore_index=True))

    users_path = Path(config.DEMO_DIR) / "users.csv"
    users_df = pd.read_csv(users_path, dtype=str) if users_path.exists() else None

    packet = build_packet(user, date, row, events, days[days["Username"] == user], users_df)
    print("=" * 70 + "\nPACKET AS TEXT (what the model will read)\n" + "=" * 70)
    print(packet_to_prompt(packet))
    print("\n" + "=" * 70 + "\nPACKET AS JSON\n" + "=" * 70)
    print(json.dumps(packet, indent=2))
    print("\nApproximate size: " + str(len(packet_to_prompt(packet).split())) + " words")
