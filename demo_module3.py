"""
demo_module3.py  --  SHOW Module 3 working, step by step (for your viva / demo)

Run from the project folder:

    python demo_module3.py                  # picks a known insider automatically
    python demo_module3.py --user LAP0338   # investigate a specific employee

What it prints:
  STEP 1  load the 5 logs (ingest.py)         -> five tables, same standard shape
  STEP 2  correlate (correlate.py)            -> ONE table for this employee
  STEP 3  timeline (timeline.py)              -> sorted, numbered events
  STEP 4  the story: the busiest after-hours day, event by event
It also saves the full timeline to  reports\\timeline_<user>.csv  (open it in Excel).
"""

import argparse
from pathlib import Path

import pandas as pd

import config
from src.correlate import filter_and_correlate, summarize_by_source
from src.ingest import load_demo_logs
from src.timeline import reconstruct_timeline, timeline_summary

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 70)
pd.set_option("display.max_columns", 20)


def banner(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def pick_default_user():
    """First known insider if the ground-truth file exists, otherwise first user in logon.csv."""
    truth = Path(config.DEMO_DIR) / "insiders_ground_truth.csv"
    if truth.exists():
        t = pd.read_csv(truth, dtype=str)
        if "user" in t.columns and len(t):
            return str(t["user"].iloc[0]).strip()
    ucol = config.COLUMN_MAPS["login"]["username"]
    head = pd.read_csv(Path(config.DEMO_DIR) / config.LOG_FILES["login"], usecols=[ucol], dtype=str, nrows=1000)
    return str(head[ucol].iloc[0]).strip().split("/")[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", help="employee ID to investigate, e.g. LAP0338")
    args = ap.parse_args()
    user = (args.user or pick_default_user()).strip().upper()

    banner(f"INVESTIGATING EMPLOYEE:  {user}")

    # ---- STEP 1 -----------------------------------------------------------
    banner("STEP 1  Load and normalise the 5 log files   (src/ingest.py)")
    logs = load_demo_logs(users=[user])
    for name, df in logs.items():
        print(f"  {name:6s} -> {len(df):>7,} events for {user}")
    print("\n  Example rows from the web log (standard shape):")
    print(logs["web"].head(3).to_string(index=False))

    # ---- STEP 2 -----------------------------------------------------------
    banner("STEP 2  Correlate: one employee, all sources, one table   (src/correlate.py)")
    corr = filter_and_correlate(logs, user)
    print(f"  Combined table: {len(corr):,} events (NOT sorted yet).  By source: {summarize_by_source(corr)}")
    print("\n  First 5 rows - notice the dates are jumbled, because sources are just stacked:")
    print(corr.head(5)[["Timestamp", "Source", "Event_Type", "Details"]].to_string(index=False))

    # ---- STEP 3 -----------------------------------------------------------
    banner("STEP 3  Reconstruct the timeline: sort by time, number the events   (src/timeline.py)")
    tl = reconstruct_timeline(corr)
    s = timeline_summary(tl)
    print(f"  {s['n_events']:,} events | first: {s['first_event']} | last: {s['last_event']}")
    print(f"  {s['n_active_days']} active days | busiest day: {s['busiest_day']} ({s['busiest_day_events']} events)")
    print("\n  First 8 events of the timeline (Event_ID 1, 2, 3 ...):")
    print(tl.head(8)[["Event_ID", "Timestamp", "Source", "Event_Type", "Details"]].to_string(index=False))

    # ---- STEP 4 -----------------------------------------------------------
    banner("STEP 4  The story: the day with the most after-hours activity")
    hhmm = tl["Timestamp"].dt.strftime("%H:%M")
    after = (hhmm < config.WORK_START) | (hhmm > config.WORK_END)       # "HH:MM" text sorts correctly
    if after.any():
        day = tl.loc[after, "Timestamp"].dt.normalize().value_counts().idxmax()
        day_events = tl[tl["Timestamp"].dt.normalize() == day]
        n_after = int(after[day_events.index].sum())
        print(f"  {day.date()}: {len(day_events)} events, {n_after} of them outside "
              f"working hours ({config.WORK_START}-{config.WORK_END}).\n")
        show = day_events[["Event_ID", "Timestamp", "Source", "Event_Type", "Details"]]
        if len(show) > 30:
            print(f"  (showing the last 30 of {len(show)} events that day)")
            show = show.tail(30)
        print(show.to_string(index=False))
    else:
        print("  No after-hours events for this employee.")

    # ---- save -------------------------------------------------------------
    out_dir = Path(config.BASE_DIR) / "reports"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"timeline_{user}.csv"
    tl.to_csv(out, index=False)
    banner(f"DONE. Full timeline saved to {out}  (open in Excel)")


if __name__ == "__main__":
    main()
