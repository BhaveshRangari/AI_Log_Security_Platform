"""
check_ingest.py  --  does Module 2 (src/ingest.py) work on YOUR real data?

Run from the project folder:
    python check_ingest.py                    one employee (first known insider) - fast
    python check_ingest.py --user AAL0706     a specific employee
    python check_ingest.py --all              all 270 employees (slower, uses more RAM)

It prints, for each of the 5 logs: rows loaded, date range, a few sample rows,
and then a PASS/FAIL list of sanity checks. It writes nothing.
"""
import argparse
import time

import pandas as pd

import config
from src.ingest import OUTPUT_COLUMNS, load_demo_logs

ap = argparse.ArgumentParser()
ap.add_argument("--user", help="employee ID to load, e.g. AAL0706")
ap.add_argument("--all", action="store_true", help="load every demo employee")
args = ap.parse_args()

# choose the employee: given -> first known insider -> first user in users.csv
user = args.user
if not user and not args.all:
    truth = config.DEMO_DIR / "insiders_ground_truth.csv"
    src = truth if truth.exists() else config.DEMO_DIR / "users.csv"
    user = pd.read_csv(src, dtype=str)["user"].iloc[0]

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 70)

print(f"Loading {'ALL employees' if args.all else 'employee ' + user} from {config.DEMO_DIR} ...")
t0 = time.time()
logs = load_demo_logs(users=None if args.all else [user])
print(f"Loaded in {time.time() - t0:.1f} seconds\n")

print(f"{'source':8s} {'rows':>10s} {'users':>6s}   first event          last event")
for name, df in logs.items():
    if df.empty:
        print(f"{name:8s} {0:>10,d} {0:>6d}   (no rows)")
        continue
    print(f"{name:8s} {len(df):>10,d} {df['Username'].nunique():>6d}   "
          f"{df['Timestamp'].min():%Y-%m-%d %H:%M}   {df['Timestamp'].max():%Y-%m-%d %H:%M}")

combined = pd.concat(logs.values(), ignore_index=True)
print("\nEvent types per source:")
print(combined.groupby(["Source", "Event_Type"]).size().to_string())

print("\nFirst 10 events of the merged data (sorted by time, just for this preview):")
print(combined.sort_values("Timestamp").head(10)[["Timestamp", "Username", "Source", "Event_Type", "Details"]].to_string(index=False))

# ---- sanity checks ----------------------------------------------------
checks = {
    "all 5 sources loaded": set(logs) == set(config.LOG_FILES),
    "every source returned rows": all(not d.empty for d in logs.values()),
    "columns are the standard 7": all(list(d.columns) == OUTPUT_COLUMNS for d in logs.values()),
    "no unreadable timestamps": not combined["Timestamp"].isna().any(),
    "usernames clean (no '/')": not combined["Username"].astype(str).str.contains("/").any(),
    "External flag only on email rows": not combined.loc[combined["Source"] != "email", "External"].any(),
    "Details text never empty": (combined["Details"].str.len() > 0).all(),
}
if not args.all:
    checks["only the requested user"] = set(combined["Username"]) == {user}

print("\nSanity checks:")
for label, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {label}")
print("\nModule 2 looks GOOD." if all(checks.values()) else "\nSome checks FAILED - send me this output.")
