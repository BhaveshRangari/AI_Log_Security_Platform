# check_risk.py  --  SANITY CHECKS for Module 4 (src/risk_ml.py)
#
#     python check_risk.py
#
# Needs the trained model first:   python train_iforest.py
#
# Part A-D use tiny hand-made data, so we know the right answer in advance.
# They also train a small test forest in a TEMP folder, never touching your real model.
# Part E runs the full pipeline on your real demo data.
#
# At the end you want:  ALL CHECKS PASSED.
# [INFO] lines are facts about your data (not pass/fail).

import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
from src.correlate import filter_and_correlate
from src.ingest import OUTPUT_COLUMNS, load_demo_logs
from src.risk_ml import (ALL_FEATURE_COLUMNS, FEATURE_COLUMNS, PERSONAL_COLUMNS, add_personal_deviation,
                         combine_scores, featurize_days, predict_isolation_forest, score_rules,
                         train_isolation_forest_offline)
from src.timeline import reconstruct_timeline

RESULTS = []


def check(ok, name, detail=""):
    RESULTS.append(bool(ok))
    print("  [" + ("PASS" if ok else "FAIL") + "] " + name + (("  (" + detail + ")") if detail else ""))


def info(text):
    print("  [INFO] " + text)


@contextmanager
def patched(**settings):
    # temporarily change settings in config.py, then put them back
    old = {k: getattr(config, k) for k in settings}
    for k, v in settings.items():
        setattr(config, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(config, k, v)


def make_events(rows, user="U1"):
    # rows: (time text, source, event type, details, pc, external)
    df = pd.DataFrame(rows, columns=["Timestamp", "Source", "Event_Type", "Details", "PC", "External"])
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["Username"] = user
    return df[OUTPUT_COLUMNS]


def expect_error(func, kind, words):
    try:
        func()
    except kind as e:
        return words.lower() in str(e).lower()
    except Exception:
        return False
    return False


WS, WE = "07:00", "18:00"      # work hours used in the hand-made tests


def main():
    # ===================== A. RULES =====================
    print("\nA. Rule scoring on hand-made events (we know the right answers)")
    with patched(SUSPICIOUS_WEB_KEYWORDS=["wikileaks", "indeed.com"], ENABLE_EXTRA_RULES=True,
                 POINTS_AFTER_HOURS=30, POINTS_USB=25, POINTS_USB_AFTER_HOURS=25,
                 POINTS_SUSPICIOUS_WEB=30, POINTS_EXTERNAL_EMAIL=20, MEDIUM_FROM=30, HIGH_FROM=60):
        ev = make_events([
            ("2010-05-03 22:00:00", "web", "Visit", "Visited www.google.com", "PC-1", False),    # 0: after hours web
            ("2010-05-03 10:00:00", "usb", "Connect", "USB device connect on PC-1", "PC-1", False),  # 1: usb in hours
            ("2010-05-03 23:00:00", "usb", "Connect", "USB device connect on PC-1", "PC-1", False),  # 2: usb after hours
            ("2010-05-03 10:30:00", "web", "Visit", "Visited www.google.com", "PC-1", False),    # 3: normal
            ("2010-05-03 11:00:00", "web", "Visit", "Visited WikiLeaks.org", "PC-1", False),     # 4: suspicious (case)
            ("2010-05-03 11:05:00", "web", "Visit", "Visited indeedxcom.net", "PC-1", False),    # 5: dot must be a real dot
            ("2010-05-03 11:10:00", "file", "Access", "Accessed file wikileaks_notes.doc", "PC-1", False),  # 6: not web
            ("2010-05-03 12:00:00", "email", "Sent", "Email to bob@gmail.com", "PC-1", True),    # 7: external mail
            ("2010-05-03 12:05:00", "email", "Sent", "Email to bob@dtaa.com", "PC-1", False),    # 8: internal mail
            ("2010-05-03 12:10:00", "login", "Logon", "Computer logon on PC-1", "PC-1", True),   # 9: External on non-email
        ])
        before = ev.copy()
        r = score_rules(ev, WS, WE)
        s = r["Risk_Score"].tolist()
        check(s[0] == 30 and r["Risk_Level"][0] == "Medium" and "after-hours" in r["Risk_Reasons"][0],
              "A1 after-hours web visit = 30 points, Medium, reason mentions after-hours")
        check(s[1] == 25 and r["Risk_Level"][1] == "Low", "A2 USB event during work hours = 25 points, Low")
        check(s[2] == 80 and r["Risk_Level"][2] == "High" and "USB device used after hours" in r["Risk_Reasons"][2],
              "A3 USB after hours = 30+25+25 = 80, High")
        check(s[3] == 0 and r["Risk_Level"][3] == "Low" and r["Risk_Reasons"][3] == "",
              "A4 ordinary daytime web visit = 0 points, no reasons")
        check(s[4] == 30 and "suspicious website" in r["Risk_Reasons"][4],
              "A5 keyword match works, ignoring capital letters")
        check(s[5] == 0, "A6 keyword 'indeed.com' does not match 'indeedxcom' (dot is a real dot)")
        check(s[6] == 0, "A7 a file named 'wikileaks_notes' is not a web visit, so no web rule")
        check(s[7] == 20 and s[8] == 0, "A8 external email = 20 points, internal email = 0")
        check(s[9] == 0, "A9 External=True on a non-email event is ignored")

        # work-hour boundaries (07:00 is inside work time, 18:00 is already after hours)
        edge = make_events([("2010-05-04 06:59:00", "file", "Access", "x", "P", False),
                            ("2010-05-04 07:00:00", "file", "Access", "x", "P", False),
                            ("2010-05-04 17:59:00", "file", "Access", "x", "P", False),
                            ("2010-05-04 18:00:00", "file", "Access", "x", "P", False)])
        check(score_rules(edge, WS, WE)["Risk_Score"].tolist() == [30, 0, 0, 30],
              "A10 boundaries: 06:59 after-hours, 07:00 ok, 17:59 ok, 18:00 after-hours")

        check(ev.equals(before), "A11 the input table is not modified")
        check(len(r) == len(ev) and list(r.index) == list(ev.index), "A12 same number of rows, same order")
        check("Risk_Reasons" not in score_rules(ev, WS, WE, with_reasons=False).columns,
              "A13 with_reasons=False leaves out the reasons column")

    with patched(POINTS_USB=90, POINTS_USB_AFTER_HOURS=25, POINTS_AFTER_HOURS=30):
        capped = score_rules(ev.iloc[[2]], WS, WE)["Risk_Score"].iloc[0]
        check(capped == 100, "A14 score never goes above 100", "90+30+25 -> " + str(capped))

    with patched(SUSPICIOUS_WEB_KEYWORDS=["wikileaks"], ENABLE_EXTRA_RULES=False):
        r2 = score_rules(ev, WS, WE)
        check(r2["Risk_Score"][4] == 0 and r2["Risk_Score"][7] == 0,
              "A15 ENABLE_EXTRA_RULES=False switches off the web and email rules")

    # ===================== B. FEATURES =====================
    print("\nB. Turning events into employee-day numbers")
    with patched(SUSPICIOUS_WEB_KEYWORDS=["wikileaks"]):
        day = make_events([
            ("2010-05-03 06:30:00", "login", "Logon", "Computer logon on PC-1", "PC-1", False),
            ("2010-05-03 09:00:00", "web", "Visit", "Visited www.google.com", "PC-1", False),
            ("2010-05-03 09:10:00", "web", "Visit", "Visited wikileaks.org", "PC-1", False),
            ("2010-05-03 17:00:00", "login", "Logoff", "Computer logoff on PC-1", "PC-1", False),
            ("2010-05-03 23:00:00", "usb", "Connect", "USB device connect on PC-2", "PC-2", False),
            ("2010-05-03 23:30:00", "email", "Sent", "Email to bob@gmail.com", "PC-2", True),
            ("2010-05-04 10:00:00", "file", "Access", "Accessed file a.doc", "PC-1", False),
        ])
        other = make_events([("2010-05-03 10:00:00", "web", "Visit", "Visited a.com", "PC-9", False)], user="U2")
        both = pd.concat([day, other], ignore_index=True)
        f = featurize_days(both, WS, WE)
        row = f[(f["Username"] == "U1") & (f["Date"] == pd.Timestamp("2010-05-03"))].iloc[0]
        expected = dict(n_events=6, after_hours_events=3, first_hour=6.5, last_hour=23.5, logon_count=1,
                        usb_events=1, web_events=2, file_events=0, email_events=1, external_emails=1,
                        suspicious_web=1, distinct_pcs=2)
        wrong = {k: (float(row[k]), v) for k, v in expected.items() if abs(float(row[k]) - v) > 1e-9}
        check(not wrong, "B1 all 12 numbers for a hand-made day are exactly right", str(wrong) if wrong else "")
        check(len(f) == 3, "B2 one row per employee and day (2 days for U1 + 1 day for U2 = 3)")
        check(all(c in f.columns for c in FEATURE_COLUMNS) and not f[FEATURE_COLUMNS].isna().any().any(),
              "B3 all 12 feature columns exist and none is empty")
        check(int(f["n_events"].sum()) == len(both), "B4 no event is lost while counting days")
        check(all(c in f.columns for c in PERSONAL_COLUMNS) and not f[PERSONAL_COLUMNS].isna().any().any(),
              "B6 the 11 'compared with his own normal' columns exist and none is empty")
        empty = featurize_days(both.iloc[0:0], WS, WE)
        check(len(empty) == 0, "B5 an empty timeline gives an empty table (no crash)")

    # ===================== C. ISOLATION FOREST =====================
    print("\nC. Isolation Forest on made-up data (trained in a temp folder)")
    rng = np.random.default_rng(0)
    n = 400
    normal = pd.DataFrame({
        "n_events": rng.normal(40, 5, n), "after_hours_events": rng.integers(0, 2, n),
        "first_hour": rng.normal(8, 0.3, n), "last_hour": rng.normal(17, 0.3, n),
        "logon_count": rng.integers(1, 3, n), "usb_events": (rng.random(n) < 0.05).astype(int),
        "web_events": rng.normal(20, 3, n), "file_events": rng.normal(5, 1, n),
        "email_events": rng.normal(8, 1, n), "external_emails": rng.integers(0, 2, n),
        "suspicious_web": 0, "distinct_pcs": 1})
    odd = pd.DataFrame([dict(n_events=300, after_hours_events=60, first_hour=1.0, last_hour=3.0, logon_count=1,
                             usb_events=40, web_events=100, file_events=120, email_events=30, external_emails=20,
                             suspicious_web=10, distinct_pcs=5)] * 6)
    train = pd.concat([normal, odd], ignore_index=True)
    train["Username"] = "T"
    train["Date"] = pd.date_range("2010-01-01", periods=len(train))

    with tempfile.TemporaryDirectory() as tmp:
        p1, p2 = Path(tmp) / "a.pkl", Path(tmp) / "b.pkl"
        train_isolation_forest_offline(train, save_path=p1)
        train_isolation_forest_offline(train, save_path=p2)
        bundle = joblib.load(p1)
        check(bundle["features"] == FEATURE_COLUMNS and list(bundle["model"].feature_names_in_) == FEATURE_COLUMNS,
              "C1 the model sees exactly the 12 behaviour numbers (no labels, no names)")

        out = predict_isolation_forest(train, p1)
        is_odd = np.arange(len(train)) >= n
        check(out.loc[is_odd, "ml_anomaly"].all(), "C2 all 6 extreme days are flagged as unusual")
        share = out.loc[~is_odd, "ml_anomaly"].mean()
        check(share <= config.IF_CONTAMINATION + 0.04, "C3 only a small share of normal days is flagged",
              format(share, ".1%") + " flagged, setting is " + format(config.IF_CONTAMINATION, ".0%"))
        check(out.loc[is_odd, "ml_score"].min() > out.loc[~is_odd, "ml_score"].median(),
              "C4 extreme days get a higher anomaly score than the typical normal day")
        out2 = predict_isolation_forest(train, p2)
        check(np.allclose(out["ml_score"], out2["ml_score"]), "C5 training twice gives identical scores (fixed seed)")
        sub = predict_isolation_forest(train.iloc[:50], p1)
        check(sub["ml_anomaly"].tolist() == out["ml_anomaly"].iloc[:50].tolist()
              and np.allclose(sub["ml_score"], out["ml_score"].iloc[:50]),
              "C6 scoring one employee alone gives the same result as scoring everybody together")
        check(expect_error(lambda: predict_isolation_forest(train, Path(tmp) / "nope.pkl"),
                           FileNotFoundError, "train_iforest"),
              "C7 missing model -> friendly message telling you to run train_iforest.py")
        check(expect_error(lambda: train_isolation_forest_offline(train.drop(columns=["usb_events"]), save_path=p1),
                           ValueError, "missing feature"), "C8 training with a missing column -> friendly error")
        check(expect_error(lambda: train_isolation_forest_offline(train.iloc[0:0], save_path=p1),
                           ValueError, "no employee-days"), "C9 training on nothing -> friendly error")

    # ===================== F. OWN-NORMAL NUMBERS =====================
    print("\nF. 'Compared with his own normal' numbers (hand-made days, we know the answers)")

    def own_days(n_days, user="U1"):
        d = pd.DataFrame({c: [0.0] * n_days for c in FEATURE_COLUMNS})
        d["n_events"] = 10.0
        d["Username"] = user
        d["Date"] = pd.date_range("2010-05-01", periods=n_days)
        return d

    base = own_days(15)
    base.loc[14, "n_events"] = 50.0                     # one very busy day among 14 usual days of 10 events
    base.loc[14, "usb_events"] = 3.0                    # and 3 USB events on a person who normally has none
    out = add_personal_deviation(base)
    usual = out.loc[:13, "n_events_vs_self"].abs().max()
    check(usual == 0 and abs(out.loc[14, "n_events_vs_self"] - 40.0) < 1e-9,
          "F1 a usual day scores 0, a day with 50 instead of the usual 10 events scores +40",
          str(round(out.loc[14, "n_events_vs_self"], 2)))
    check(abs(out.loc[14, "usb_events_vs_self"] - 3.0) < 1e-9 and out.loc[:13, "usb_events_vs_self"].abs().max() == 0,
          "F2 3 USB events for someone who normally has 0 scores +3")
    short = add_personal_deviation(own_days(5).assign(n_events=[10, 10, 10, 10, 90.0]))
    check(short[PERSONAL_COLUMNS].abs().max().max() == 0,
          "F3 an employee with fewer than 10 days has no reliable baseline, so every number is 0")
    two = pd.concat([base, own_days(15, "U2").assign(n_events=[100.0] * 15)], ignore_index=True)
    together = add_personal_deviation(two)
    alone = add_personal_deviation(base)
    check(np.allclose(together.loc[together["Username"] == "U1", PERSONAL_COLUMNS].to_numpy(),
                      alone[PERSONAL_COLUMNS].to_numpy()),
          "F4 one employee's numbers do not depend on the other employees (same alone or together)")
    before = base.copy()
    add_personal_deviation(base)
    check(base.equals(before), "F5 the input table is not modified")

    with tempfile.TemporaryDirectory() as tmp2:
        enriched = add_personal_deviation(train)
        pa, pb = Path(tmp2) / "all.pkl", Path(tmp2) / "own.pkl"
        train_isolation_forest_offline(enriched, save_path=pa, features=ALL_FEATURE_COLUMNS)
        train_isolation_forest_offline(enriched, save_path=pb, features=PERSONAL_COLUMNS)
        ba, bb = joblib.load(pa), joblib.load(pb)
        check(ba["features"] == ALL_FEATURE_COLUMNS and bb["features"] == PERSONAL_COLUMNS,
              "F6 a model remembers which numbers it was trained on (23 or 11)")
        oa = predict_isolation_forest(enriched, pa)
        ob = predict_isolation_forest(enriched, pb)
        check(oa.loc[is_odd, "ml_anomaly"].all() and ob.loc[is_odd, "ml_anomaly"].all(),
              "F7 the extreme days are still flagged with the 23-number and the 11-number model")
        check(expect_error(lambda: predict_isolation_forest(train, pa), ValueError, "missing feature"),
              "F8 predicting without the numbers the model needs -> friendly error")

    # ===================== D. COMBINING =====================
    print("\nD. Combining rules + forest into Confidence")
    d1, d2 = pd.Timestamp("2010-05-03"), pd.Timestamp("2010-05-04")
    sc = pd.DataFrame({
        "Event_ID": range(1, 7), "Username": "U1",
        "Timestamp": [d1 + pd.Timedelta(hours=1), d2 + pd.Timedelta(hours=1), d1 + pd.Timedelta(hours=2),
                      d2 + pd.Timedelta(hours=2), d1 + pd.Timedelta(hours=3), pd.Timestamp("2010-06-01")],
        "Risk_Level": ["High", "High", "Low", "Low", "Medium", "Low"]})
    ml = pd.DataFrame({"Username": ["U1", "U1"], "Date": [d1, d2], "ml_anomaly": [True, False], "ml_score": [0.7, 0.4]})
    c = combine_scores(sc, ml)
    check(c["Confidence"].tolist() == ["High", "Medium", "Medium", "Low", "Medium", "Low"],
          "D1 High+unusual=High, one signal=Medium, none=Low", str(c["Confidence"].tolist()))
    cm = combine_scores(sc, ml, rule_level="Medium")
    check(cm["Confidence"].tolist() == ["High", "Medium", "Medium", "Low", "High", "Low"],
          "D2 softer setting rule_level='Medium' lifts a Medium-rule event on an unusual day to High")
    check(bool(c["ml_anomaly"].iloc[5]) is False and c["ml_score"].iloc[5] == 0.0,
          "D3 an event on a day without a forest result gets ml_anomaly=False, score 0")
    check(c["Event_ID"].tolist() == [1, 2, 3, 4, 5, 6] and len(c) == len(sc),
          "D4 row order and Event_ID are unchanged")
    check(expect_error(lambda: combine_scores(sc, ml, rule_level="Low"), ValueError, "rule_level"),
          "D5 a wrong rule_level -> friendly error")

    # ===================== E. REAL DATA =====================
    print("\nE. Real demo data, full pipeline")
    keywords_with_slash = [k for k in config.SUSPICIOUS_WEB_KEYWORDS if "/" in k]
    check(not keywords_with_slash, "E1 no keyword in config.py contains '/' (web log keeps only the website name)",
          ("remove: " + str(keywords_with_slash)) if keywords_with_slash else "")

    model_path = Path(config.IFOREST_PATH)
    if not model_path.exists():
        check(False, "E2 trained model exists", "not found at " + str(model_path) + " -> run:  python train_iforest.py")
        return finish()
    bundle = joblib.load(model_path)
    kind = {tuple(FEATURE_COLUMNS): "12 company-wide numbers", tuple(ALL_FEATURE_COLUMNS): "23 numbers (company + own-normal)",
            tuple(PERSONAL_COLUMNS): "11 own-normal numbers"}.get(tuple(bundle["features"]))
    check(kind is not None, "E2 trained model exists and uses a valid set of numbers", str(kind))

    demo = Path(config.DEMO_DIR)
    truth_path = demo / "insiders_ground_truth.csv"
    truth = pd.read_csv(truth_path, dtype=str) if truth_path.exists() else None
    if truth is not None and "user" in truth.columns:
        truth["user"] = truth["user"].str.strip()
        insider = truth["user"].iloc[0]
        normal_user = None
        users_path = demo / "users.csv"
        if users_path.exists():
            u = pd.read_csv(users_path, dtype=str)
            col = "user" if "user" in u.columns else u.columns[0]
            others = [x for x in u[col].str.strip() if x not in set(truth["user"])]
            normal_user = others[0] if others else None
    else:
        info("No insiders_ground_truth.csv - using the first two users of logon.csv.")
        ucol = config.COLUMN_MAPS["login"]["username"]
        head = pd.read_csv(demo / config.LOG_FILES["login"], usecols=[ucol], dtype=str, nrows=50000)
        names = list(dict.fromkeys(head[ucol].str.strip().str.split("/").str[-1]))
        insider, normal_user = names[0], (names[1] if len(names) > 1 else None)

    test_users = [insider] + ([normal_user] if normal_user else [])
    info("Test users: " + ", ".join(test_users))
    logs = load_demo_logs(users=test_users)

    for user in test_users:
        tl = reconstruct_timeline(filter_and_correlate(logs, user))
        scored = score_rules(tl)
        daily = predict_isolation_forest(featurize_days(tl))
        final = combine_scores(scored, daily)

        ok_cols = {"Risk_Score", "Risk_Level", "Risk_Reasons", "ml_anomaly", "ml_score", "Confidence"} <= set(final.columns)
        check(ok_cols and len(final) == len(tl) and final["Event_ID"].tolist() == tl["Event_ID"].tolist(),
              "E3 [" + user + "] pipeline runs; every event kept, same order, all result columns present",
              format(len(final), ",") + " events")
        check(final["Risk_Score"].between(0, 100).all() and set(final["Risk_Level"]) <= {"Low", "Medium", "High"}
              and set(final["Confidence"]) <= {"Low", "Medium", "High"} and not final["ml_score"].isna().any(),
              "E4 [" + user + "] scores are 0-100, labels are valid, no empty forest scores")
        expected_high = (final["Risk_Level"] == "High") & final["ml_anomaly"]
        check(((final["Confidence"] == "High") == expected_high).all(),
              "E5 [" + user + "] Confidence is High exactly when rules=High AND the day is unusual")
        check(int(daily["n_events"].sum()) == len(tl),
              "E6 [" + user + "] employee-day counts add up to the number of events")

        lv = final["Risk_Level"].value_counts().to_dict()
        cf = final["Confidence"].value_counts().to_dict()
        info(user + ": rule levels " + str(lv) + " | confidence " + str(cf))
        info(user + ": " + str(int(daily["ml_anomaly"].sum())) + " of " + str(len(daily)) + " days flagged unusual by the forest")

        if truth is not None and user == insider:
            row = truth[truth["user"] == insider].iloc[0]
            start = pd.to_datetime(row.get("start"), errors="coerce")
            end = pd.to_datetime(row.get("end"), errors="coerce")
            if pd.notna(start) and pd.notna(end):
                d = daily.copy()
                inside = (d["Date"] >= start.normalize()) & (d["Date"] <= end.normalize())
                if inside.any() and (~inside).any():
                    info("insider's attack-window days flagged unusual: " + format(d.loc[inside, "ml_anomaly"].mean(), ".0%")
                         + " | all other days: " + format(d.loc[~inside, "ml_anomaly"].mean(), ".0%"))
                w = final[(final["Timestamp"] >= start.normalize()) & (final["Timestamp"] < end.normalize() + pd.Timedelta(days=1))]
                info("insider's events inside the window by Confidence: " + str(w["Confidence"].value_counts().to_dict()))

    finish()


def finish():
    passed = sum(RESULTS)
    print("\n" + str(passed) + " of " + str(len(RESULTS)) + " checks passed.")
    if all(RESULTS):
        print("ALL CHECKS PASSED - Module 4 is good to go.")
        return 0
    print("SOME CHECKS FAILED - copy the [FAIL] lines and send them to me.")
    return 1


if __name__ == "__main__":
    sys.exit(main() or (0 if all(RESULTS) else 1))
