# check_dataset.py  --  PROOF that we work on the real CERT r4.2 malicious data
#
#     python check_dataset.py
#     python check_dataset.py --answers "D:\path\to\answers\answers"     (if it cannot find them)
#
# What it does (it only READS your files):
#   1. finds the official answer key (insiders.csv + the 70 files named r4.2-<scenario>-<USER>.csv)
#   2. counts insiders, scenarios and malicious events and compares them with the published
#      r4.2 numbers (70 insiders, 7,323 malicious events)
#   3. checks that every malicious event of the answer key really exists in YOUR demo logs
#   4. saves the exact malicious events to  data\demo\malicious_events_ground_truth.csv
#      (later used to label the exact malicious DAYS, which is fairer than "whole attack window")
#
# At the end you want: ALL CHECKS PASSED.

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

import config
from src.ingest import load_demo_logs
from src.population import demo_user_list

PUBLISHED_INSIDERS = 70               # r4.2 insiders (published papers; also your own insiders.csv)
PUBLISHED_MALICIOUS_EVENTS = 7323     # r4.2 malicious events reported in published papers

# answer-key log type -> our Source name
SOURCE_OF = {"logon": "login", "device": "usb", "http": "web", "file": "file", "email": "email"}

RESULTS = []


def check(ok, name, detail=""):
    RESULTS.append(bool(ok))
    print("  [" + ("PASS" if ok else "FAIL") + "] " + name + (("  (" + detail + ")") if detail else ""))


def info(text):
    print("  [INFO] " + text)


def find_answers(given):
    # returns the folder that contains insiders.csv
    if given:
        return Path(given)
    base = Path(config.BASE_DIR)
    hits = []
    raw = base / "r4.2"
    if raw.exists():
        hits = [p.parent for p in raw.rglob("insiders.csv")]
    hits = [h for h in hits if any(h.rglob("r4.2-*.csv"))]
    return hits[0] if hits else None


def read_answer_file(path):
    # each line:  type,{id},date,user,pc,...more fields   -> we keep only the first five fields
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for fields in csv.reader(f):
            if len(fields) >= 5:
                rows.append(fields[:5])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", help="folder that contains insiders.csv and the r4.2-* answer files")
    args = parser.parse_args()

    answers = find_answers(args.answers)
    if answers is None or not (Path(answers) / "insiders.csv").exists():
        sys.exit("Could not find the answer key (insiders.csv + r4.2-* files). "
                 "Use  --answers \"folder path\"")
    answers = Path(answers)
    print("Answer key folder: " + str(answers))

    # ---------------- A. insiders.csv ----------------
    print("\nA. insiders.csv (the official list of malicious users)")
    ins = pd.read_csv(answers / "insiders.csv", dtype=str)
    ins.columns = [c.strip().lower() for c in ins.columns]
    user_col = next((c for c in ("user", "user_id", "userid", "username") if c in ins.columns), None)
    if user_col is None:
        sys.exit("insiders.csv has no user column. Columns: " + str(list(ins.columns)))
    if "dataset" in ins.columns:
        ins = ins[ins["dataset"].astype(str).str.strip().isin([config.DATASET_VERSION, config.DATASET_VERSION + "0"])]
    ins["user"] = ins[user_col].str.strip().str.upper()
    ins = ins.drop_duplicates("user")
    ins["start"] = pd.to_datetime(ins.get("start"), errors="coerce")
    ins["end"] = pd.to_datetime(ins.get("end"), errors="coerce")
    per_scenario = ins["scenario"].astype(str).str.strip().value_counts().sort_index().to_dict()

    check(len(ins) == PUBLISHED_INSIDERS, "A1 number of r4.2 insiders equals the published 70", str(len(ins)))
    info("insiders per scenario: " + str(per_scenario))

    # ---------------- B. the per-insider answer files ----------------
    print("\nB. The per-insider answer files (the exact malicious events)")
    files = sorted(answers.rglob("r4.2-*.csv"))
    events = []
    bad_user_lines = 0
    for f in files:
        parts = f.stem.split("-")                  # r4.2 - scenario - USER
        scenario, file_user = parts[1], parts[2].upper()
        for typ, event_id, date, user, pc in read_answer_file(f):
            events.append({"scenario": scenario, "file_user": file_user, "type": typ.strip().lower(),
                           "date": date.strip(), "user": user.strip().upper(), "pc": pc.strip()})
            if user.strip().upper() != file_user:
                bad_user_lines += 1
    ev = pd.DataFrame(events)
    ev["own_account"] = ev["user"] == ev["file_user"]       # False = done under ANOTHER employee's account

    files_per_scenario = pd.Series([f.stem.split("-")[1] for f in files]).value_counts().sort_index().to_dict()
    check(len(files) == len(ins), "B1 one answer file per insider", str(len(files)) + " files")
    check(files_per_scenario == per_scenario, "B2 files per scenario match insiders.csv", str(files_per_scenario))
    check(set(ev["file_user"]) == set(ins["user"]), "B3 the file names and insiders.csv list exactly the same users")
    other = ev[~ev["own_account"]]
    only_s3 = bool(other["scenario"].eq("3").all()) if len(other) else True
    check(only_s3, "B4 events under ANOTHER employee's account appear only in scenario 3 (he logs in as his supervisor)",
          str(len(other)) + " events" + ((" in scenarios " + str(sorted(other["scenario"].unique()))) if len(other) else ""))
    if len(other):
        info("accounts used by the insiders but belonging to someone else: " + str(sorted(other["user"].unique())))
        info("those events by log type: " + str(other["type"].value_counts().to_dict()))
    check(len(ev) == PUBLISHED_MALICIOUS_EVENTS, "B5 total malicious events equals the published 7,323",
          format(len(ev), ",") + " events")

    ev["Timestamp"] = pd.to_datetime(ev["date"], format=config.TIMESTAMP_FORMAT, errors="coerce")
    check(ev["Timestamp"].notna().all(), "B6 every malicious event has a readable date")
    ev["Source"] = ev["type"].map(SOURCE_OF)
    check(ev["Source"].notna().all(), "B7 every event type is one of logon/device/http/file/email")
    ev["Date"] = ev["Timestamp"].dt.normalize()

    table = ev.pivot_table(index="scenario", columns="Source", values="user", aggfunc="count", fill_value=0)
    info("malicious events per scenario and log type:")
    for line in table.to_string().splitlines():
        info("   " + line)
    days = ev.drop_duplicates(["user", "Date"])
    info("malicious employee-days (a day with at least one malicious event): " + format(len(days), ","))
    info("first malicious event: " + str(ev["Timestamp"].min()) + " | last: " + str(ev["Timestamp"].max()))

    # events against the window given in insiders.csv (judged on the insider who owns the file)
    w = ev.merge(ins[["user", "start", "end"]], left_on="file_user", right_on="user", how="left", suffixes=("", "_ins"))
    inside = (w["Timestamp"] >= w["start"].dt.normalize()) & (w["Timestamp"] < w["end"].dt.normalize() + pd.Timedelta(days=1))
    info("malicious events inside the start-end window of insiders.csv: " + format(int(inside.sum()), ",")
         + " of " + format(len(w), ","))

    # ---------------- C. are these events in OUR demo logs? ----------------
    print("\nC. Do our demo logs contain these malicious events?")
    print("   (reading the demo logs of the 70 insiders; may take a few minutes)")
    other_accounts = sorted(set(ev.loc[~ev["own_account"], "user"]))
    logs = load_demo_logs(users=sorted(set(ins["user"]) | set(other_accounts)))
    have = set()
    for source, df in logs.items():
        if df is None or len(df) == 0:
            continue
        have.update(zip([source] * len(df), df["Timestamp"], df["Username"].astype(str).str.upper()))
    ev["in_demo"] = [(s, t, u) in have for s, t, u in zip(ev["Source"], ev["Timestamp"], ev["user"])]
    mine = ev[ev["own_account"]]
    other = ev[~ev["own_account"]]                       # taken again now that the in_demo column exists
    found = int(mine["in_demo"].sum())
    share = found / max(len(mine), 1)
    check(share >= 0.99, "C1 at least 99% of the events under the insiders' OWN accounts exist in our demo logs",
          format(found, ",") + " of " + format(len(mine), ",") + " = " + format(share, ".2%"))
    if len(other):
        demo_users = set(demo_user_list())
        in_demo_accounts = [u for u in other_accounts if u in demo_users]
        o_found = int(other["in_demo"].sum())
        info("events under another employee's account found in our demo logs: " + str(o_found) + " of " + str(len(other))
             + " (their accounts in the demo subset: " + str(len(in_demo_accounts)) + " of " + str(len(other_accounts)) + ")")
        info("an account missing from the demo subset (not chosen by prefilter.py) cannot show those events")
    by_type = mine.groupby("Source")["in_demo"].agg(["sum", "count"])
    for source, row in by_type.iterrows():
        info("   " + format(source, "6") + format(int(row["sum"]), ">7,") + " of " + format(int(row["count"]), ">7,") + " found")

    # ---------------- save ----------------
    out = Path(config.DEMO_DIR) / "malicious_events_ground_truth.csv"
    ev[["scenario", "file_user", "user", "own_account", "Source", "Timestamp", "pc", "in_demo"]] \
        .rename(columns={"file_user": "owner", "user": "Username", "pc": "PC"}).to_csv(out, index=False)
    info("saved the exact malicious events to " + str(out))

    passed = sum(RESULTS)
    print("\n" + str(passed) + " of " + str(len(RESULTS)) + " checks passed.")
    if all(RESULTS):
        print("ALL CHECKS PASSED - our data matches the official CERT r4.2 answer key.")
        return 0
    print("SOME CHECKS FAILED - copy the [FAIL] lines and send them to me.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
