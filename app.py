# app.py  --  THE GUI SERVER  (connects every module of the project to one screen)
#
#     python app.py                  then open  http://127.0.0.1:5000  in the browser
#     python app.py --port 5050      (if port 5000 is busy)
#
# What happens when you click an employee and a day:
#   ingest.py       loads the 5 log files of that employee
#   correlate.py    joins them into one table
#   timeline.py     sorts them and numbers the events
#   risk_ml.py      rules + Isolation Forest give the risk of every event and day
#   evidence.py     turns the chosen day into an evidence packet
#   explain.py      the explanation layer writes (and checks) the explanation
#
# Nothing is retrained here. The saved forest (models\isolation_forest.pkl) and the saved day
# table (models\day_table.pkl) are only LOADED. The answer key is read only when you press the
# "answer key" switch in the GUI (evaluation view); the detection never sees it.

import argparse
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, send_from_directory

import config
from src.correlate import filter_and_correlate
from src.evidence import build_packet
from src.explain import backend_status, explain_packet
from src.ingest import load_demo_logs
from src.population import load_or_build_day_table
from src.risk_ml import predict_isolation_forest, score_rules
from src.timeline import reconstruct_timeline

GUI_DIR = Path(config.BASE_DIR) / "gui"
app = Flask(__name__, static_folder=None)

STATE = {}                   # day table, employee table (filled once at start)
EVENTS = {}                  # employee -> that employee's scored timeline (kept for the last few employees)
EXPLANATIONS = {}            # (employee, date) -> explanation result
MAX_CACHED_EMPLOYEES = 12
MAX_EVENT_ROWS = 600         # most events sent to the browser for one day
_user_locks = defaultdict(threading.Lock)
_guard = threading.Lock()


def ns(series):
    return pd.to_datetime(series).dt.normalize().astype("datetime64[ns]")


# ---------------------------------------------------------------------------
# start-up: load the saved day table and score it with the saved forest
# ---------------------------------------------------------------------------
def load_state():
    print("Loading the day table and the saved Isolation Forest ...")
    table = load_or_build_day_table()
    table["Username"] = table["Username"].astype(str).str.strip().str.upper()
    table["Date"] = ns(table["Date"])
    days = predict_isolation_forest(table)
    days["rule_high"] = days["rule_high"].fillna(False).astype(bool)
    days["ml_anomaly"] = days["ml_anomaly"].astype(bool)
    days["both"] = days["rule_high"] & days["ml_anomaly"]
    days["one"] = days["rule_high"] ^ days["ml_anomaly"]
    days["confidence"] = np.where(days["both"], "High", np.where(days["one"], "Medium", "Low"))   # same rule as combine_scores
    days = days.sort_values(["Username", "Date"]).reset_index(drop=True)

    users_path = Path(config.DEMO_DIR) / "users.csv"
    users = pd.read_csv(users_path, dtype=str) if users_path.exists() else pd.DataFrame({"user": []})
    users["user"] = users["user"].astype(str).str.strip().str.upper()

    emp = days.groupby("Username").agg(days=("Date", "size"), both=("both", "sum"), one=("one", "sum"),
                                        anomalies=("ml_anomaly", "sum"), peak=("ml_score", "max")).reset_index()
    keep = [c for c in ("user", "employee_name", "role", "department") if c in users.columns]
    emp = emp.merge(users[keep].drop_duplicates("user"), left_on="Username", right_on="user", how="left")
    emp = emp.sort_values(["both", "anomalies", "peak"], ascending=False).reset_index(drop=True)

    STATE.update(days=days, users=users, emp=emp, by_user={u: g for u, g in days.groupby("Username")})
    print("  " + format(len(days), ",") + " employee-days, " + str(len(emp)) + " employees ready.")


def text_or_none(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) or str(value) == "nan" else str(value)


def employee_info(user):
    row = STATE["emp"][STATE["emp"]["Username"] == user]
    if row.empty:
        return None
    r = row.iloc[0]
    return {"id": user, "name": text_or_none(r.get("employee_name")), "role": text_or_none(r.get("role")),
            "department": text_or_none(r.get("department")), "days": int(r["days"]), "both": int(r["both"]),
            "one": int(r["one"]), "anomalies": int(r["anomalies"]), "peak": round(float(r["peak"]), 3)}


# ---------------------------------------------------------------------------
# the employee's events: ingest -> correlate -> timeline -> risk rules  (cached)
# ---------------------------------------------------------------------------
def get_events(user):
    with _guard:
        if user in EVENTS:
            return EVENTS[user]
        lock = _user_locks[user]
    with lock:
        if user in EVENTS:
            return EVENTS[user]
        logs = load_demo_logs(users=[user])                    # ingest.py
        try:
            corr = filter_and_correlate(logs, user)            # correlate.py
        except ValueError:
            return pd.DataFrame()
        tl = reconstruct_timeline(corr)                        # timeline.py
        tl = score_rules(tl)                                   # risk_ml.py (rules)
        tl["Date"] = ns(tl["Timestamp"])
        with _guard:
            if len(EVENTS) >= MAX_CACHED_EMPLOYEES:
                EVENTS.pop(next(iter(EVENTS)))
            EVENTS[user] = tl
        return tl


def prewarm(n=4):
    # load the riskiest employees in the background so the first clicks are fast
    for user in STATE["emp"]["Username"].head(n):
        try:
            get_events(user)
            print("  ready: " + user)
        except Exception as e:
            print("  could not preload " + user + ": " + str(e)[:80])


def parse_day(text):
    try:
        return pd.Timestamp(text).normalize()
    except Exception:
        return None


def day_row_of(user, date):
    g = STATE["by_user"].get(user)
    if g is None:
        return None
    hit = g[g["Date"] == date]
    return None if hit.empty else hit.iloc[0]


def day_packet(user, date):
    # returns (packet, events of that day) or raises ValueError with a readable message
    row = day_row_of(user, date)
    if row is None:
        raise ValueError("No such day in the day table.")
    tl = get_events(user)
    if tl is None or tl.empty:
        raise ValueError("No events found for this employee.")
    events = tl[tl["Date"] == date]
    packet = build_packet(user, date, row, events, STATE["by_user"][user], STATE["users"])
    return packet, events


# ---------------------------------------------------------------------------
# pages and files
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(GUI_DIR, "index.html")


@app.route("/gui/<path:name>")
def gui_file(name):
    return send_from_directory(GUI_DIR, name)


# ---------------------------------------------------------------------------
# data for the screens
# ---------------------------------------------------------------------------
@app.route("/api/status")
def api_status():
    days = STATE["days"]
    return jsonify({"explain": backend_status(), "employees": int(len(STATE["emp"])), "days": int(len(days)),
                    "first_date": days["Date"].min().strftime("%Y-%m-%d"), "last_date": days["Date"].max().strftime("%Y-%m-%d"),
                    "work_hours": config.WORK_START + "-" + config.WORK_END})


@app.route("/api/overview")
def api_overview():
    days, emp = STATE["days"], STATE["emp"]
    watch = [employee_info(u) for u in emp["Username"].head(20)]
    return jsonify({
        "kpi": {"employees": int(len(emp)), "days": int(len(days)), "both": int(days["both"].sum()),
                "one": int(days["one"].sum()), "anomalies": int(days["ml_anomaly"].sum())},
        "watchlist": watch,
    })


@app.route("/api/employees")
def api_employees():
    emp = STATE["emp"]
    out = []
    for r in emp.itertuples():
        out.append({"id": r.Username, "role": text_or_none(getattr(r, "role", None)), "both": int(r.both), "one": int(r.one)})
    return jsonify(out)


@app.route("/api/employee/<user>")
def api_employee(user):
    user = user.strip().upper()
    info = employee_info(user)
    if info is None:
        return jsonify(error="Unknown employee: " + user), 404
    g = STATE["by_user"][user]
    rows = []
    for r in g.itertuples():
        rows.append({"d": r.Date.strftime("%Y-%m-%d"), "n": int(r.n_events), "ah": int(r.after_hours_events), "usb": int(r.usb_events),
                     "c": r.confidence, "s": round(float(r.ml_score), 3), "a": bool(r.ml_anomaly), "r": bool(r.rule_high)})
    return jsonify({"info": info, "days": rows})


@app.route("/api/day/<user>/<date>")
def api_day(user, date):
    user = user.strip().upper()
    day = parse_day(date)
    if day is None:
        return jsonify(error="Bad date: " + date), 400
    try:
        packet, events = day_packet(user, day)
    except ValueError as e:
        return jsonify(error=str(e)), 404
    rows = []
    for r in events.head(MAX_EVENT_ROWS).itertuples():
        reasons = [p.strip() for p in str(r.Risk_Reasons).split("; ")] if "Risk_Reasons" in events.columns and str(r.Risk_Reasons) else []
        rows.append({"id": int(r.Event_ID), "t": r.Timestamp.strftime("%H:%M:%S"), "src": str(r.Source), "type": str(r.Event_Type),
                     "det": str(r.Details), "pc": str(r.PC), "score": int(r.Risk_Score), "lvl": str(r.Risk_Level),
                     "why": reasons, "ext": bool(r.External)})
    return jsonify({"packet": packet, "events": rows, "total_events": int(len(events))})


@app.route("/api/explain/<user>/<date>")
def api_explain(user, date):
    user = user.strip().upper()
    day = parse_day(date)
    if day is None:
        return jsonify(error="Bad date: " + date), 400
    key = (user, day.strftime("%Y-%m-%d"))
    try:
        packet, _ = day_packet(user, day)
    except ValueError as e:
        return jsonify(error=str(e)), 404
    mode_now = backend_status()["local_ready"]
    cached = EXPLANATIONS.get(key)
    if cached is not None and cached["mode"] == mode_now:          # redo it if the local model has just been started
        return jsonify(cached["result"])
    result = explain_packet(packet)
    EXPLANATIONS[key] = {"mode": mode_now, "result": result}
    return jsonify(result)


# ---------------------------------------------------------------------------
# evaluation view: the answer key and the saved coverage report
# ---------------------------------------------------------------------------
@app.route("/api/truth")
def api_truth():
    demo = Path(config.DEMO_DIR)
    insiders, days = {}, {}
    p = demo / "insiders_ground_truth.csv"
    if p.exists():
        t = pd.read_csv(p, dtype=str)
        for r in t.itertuples():
            insiders[str(r.user).strip().upper()] = str(getattr(r, "scenario", "") or "")
    m = demo / "malicious_events_ground_truth.csv"
    if m.exists():
        mal = pd.read_csv(m, dtype={"Username": str})
        if "own_account" in mal.columns:
            mal = mal[mal["own_account"].astype(str).str.lower() == "true"]
        mal["Username"] = mal["Username"].astype(str).str.strip().str.upper()
        mal["D"] = pd.to_datetime(mal["Timestamp"]).dt.strftime("%Y-%m-%d")
        for u, g in mal.groupby("Username"):
            days[u] = sorted(g["D"].unique().tolist())
    return jsonify({"available": bool(insiders), "insiders": insiders, "days": days})


@app.route("/api/validation")
def api_validation():
    p = Path(config.REPORTS_DIR) / "coverage_summary.txt"
    if not p.exists():
        return jsonify({"text": None})
    return jsonify({"text": p.read_text(encoding="utf-8", errors="replace")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-prewarm", action="store_true", help="do not preload the riskiest employees")
    args = ap.parse_args()
    if not GUI_DIR.exists():
        raise SystemExit("The folder " + str(GUI_DIR) + " is missing. Put the 'gui' folder next to app.py.")
    load_state()
    if not args.no_prewarm:
        threading.Thread(target=prewarm, daemon=True).start()
    print("\nOpen  http://127.0.0.1:" + str(args.port) + "  in your browser.   (Ctrl+C stops the server)\n")
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
