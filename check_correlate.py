"""
check_correlate.py  --  SANITY CHECKS for Module 3 (correlate.py + timeline.py)

Run from the project folder:

    python check_correlate.py                  # auto-picks one insider + one normal user
    python check_correlate.py --user LAP0338   # also test one specific employee
    python check_correlate.py --save           # also save the insider's timeline as a CSV

It prints [PASS] / [FAIL] / [INFO] lines. At the end you want:  ALL CHECKS PASSED.
It only READS your demo data. It writes nothing unless you add --save (a few MB at most).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

import config
from src.correlate import filter_and_correlate, summarize_by_source
from src.ingest import OUTPUT_COLUMNS, load_demo_logs
from src.timeline import SOURCE_ORDER, reconstruct_timeline, timeline_summary

RESULTS = []          # list of (True/False, name)


def check(ok: bool, name: str, detail: str = ""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def info(text: str):
    print(f"  [INFO] {text}")


def expect_error(func, must_contain: str) -> bool:
    """True if func() raises ValueError whose message contains `must_contain`."""
    try:
        func()
    except ValueError as e:
        return must_contain.lower() in str(e).lower()
    except Exception:
        return False
    return False


# --------------------------------------------------------------------------
# helpers to pick test users
# --------------------------------------------------------------------------
def _user_column(df: pd.DataFrame):
    """Find the column that holds usernames (named 'user' or 'user_id' or 'username')."""
    for name in ("user", "user_id", "username", "Username"):
        if name in df.columns:
            return name
    return None


def pick_users(extra_user=None):
    """Return (insider, normal, truth_table). Uses the ground-truth file if present,
    and quietly falls back to reading logon.csv if the helper files look different."""
    demo = Path(config.DEMO_DIR)
    truth_path = demo / "insiders_ground_truth.csv"
    users_path = demo / "users.csv"

    insiders, truth = [], None
    if truth_path.exists():
        t = pd.read_csv(truth_path, dtype=str)
        col = _user_column(t)
        if col:
            t = t.rename(columns={col: "user"})
            truth = t
            insiders = sorted(t["user"].astype(str).str.strip().unique())
        else:
            info("insiders_ground_truth.csv has no user column; ignoring it.")

    everyone = []
    if users_path.exists():
        u = pd.read_csv(users_path, dtype=str)
        col = _user_column(u)
        if col:
            everyone = sorted(u[col].astype(str).str.strip().unique())
    if not everyone:                                   # fallback: read the first rows of logon.csv
        ucol = config.COLUMN_MAPS["login"]["username"]
        head = pd.read_csv(demo / config.LOG_FILES["login"], usecols=[ucol], dtype=str, nrows=200_000)
        everyone = sorted(head[ucol].astype(str).str.strip().str.rsplit("/", n=1).str[-1].unique())

    normals = [u for u in everyone if u not in set(insiders)]
    insider = insiders[0] if insiders else everyone[0]
    normal = normals[0] if normals else everyone[-1]
    if normal == insider and len(everyone) > 1:        # never test the same person twice
        normal = everyone[-1] if everyone[-1] != insider else everyone[0]
    return insider, normal, truth


def independent_counts(demo_dir: Path, targets: list) -> dict:
    """Count each target's rows straight from the demo CSV files, WITHOUT using ingest.py.
    Returns {user: {source: count_of_rows_with_a_readable_date}}.  This is our 'answer key'."""
    wanted = {t.upper() for t in targets}
    out = {t: {} for t in targets}
    for source, fname in config.LOG_FILES.items():
        cm = config.COLUMN_MAPS[source]
        ucol, dcol = cm["username"], cm["timestamp"]
        counts = {t.upper(): 0 for t in targets}
        for chunk in pd.read_csv(demo_dir / fname, usecols=[ucol, dcol], dtype=str, chunksize=500_000):
            names = chunk[ucol].astype(str).str.strip().str.split("/").str[-1].str.upper()
            hit = chunk[names.isin(wanted)].copy()
            if hit.empty:
                continue
            hit_names = names[names.isin(wanted)]
            ok_date = pd.to_datetime(hit[dcol], format=config.TIMESTAMP_FORMAT, errors="coerce").notna()
            for name, good in zip(hit_names, ok_date):
                if good:
                    counts[name] += 1
        for t in targets:
            out[t][source] = counts[t.upper()]
    return out


def row_fingerprint(df: pd.DataFrame) -> int:
    """One number that changes if any row's content changes (order of rows ignored)."""
    h = pd.util.hash_pandas_object(df[OUTPUT_COLUMNS].astype(str), index=False)
    return int(h.astype("uint64").sum() % (2 ** 63))


# --------------------------------------------------------------------------
# the checks
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", help="also test this specific employee")
    ap.add_argument("--save", action="store_true", help="save the insider's timeline to reports/")
    args = ap.parse_args()
    if args.user:
        args.user = args.user.strip().upper()          # CERT user IDs are upper-case

    demo = Path(config.DEMO_DIR)
    print(f"Demo folder: {demo}")
    insider, normal, truth = pick_users(args.user)
    test_users = list(dict.fromkeys([insider, normal] + ([args.user] if args.user else [])))
    info(f"Test users -> insider: {insider} | normal: {normal}" + (f" | extra: {args.user}" if args.user else ""))

    print("\nLoading logs for the test users only (reads the big files in pieces; may take a minute)...")
    logs = load_demo_logs(users=test_users)
    loaded_total = sum(len(df) for df in logs.values())
    info("Rows loaded: " + ", ".join(f"{k}={len(v):,}" for k, v in logs.items()))

    # ---------------- A. correlate.py ----------------
    print("\nA. correlate.py  (one employee, all five sources, one table)")
    corr = {u: filter_and_correlate(logs, u) for u in test_users}
    c = corr[insider]

    check(list(c.columns) == OUTPUT_COLUMNS, "A1 output has exactly the 7 standard columns, in order")
    check(len(c) > 0 and (c["Username"].astype(str) == insider).all(),
          "A2 every row belongs to the chosen employee", f"{len(c):,} rows")

    # A3: no event lost / invented, compared with an independent count from the raw demo files
    answer_key = independent_counts(demo, test_users)
    all_equal = True
    for u in test_users:
        got = summarize_by_source(corr[u])
        for src in config.LOG_FILES:
            if got.get(src, 0) != answer_key[u][src]:
                all_equal = False
                info(f"MISMATCH {u}/{src}: correlate={got.get(src, 0)} raw-file={answer_key[u][src]}")
    check(all_equal, "A3 per-source row counts match an independent count of the raw demo files")

    check(sum(len(corr[u]) for u in test_users) == loaded_total,
          "A4 nobody leaks: the test users' tables add up to all loaded rows",
          f"{sum(len(corr[u]) for u in test_users):,} = {loaded_total:,}")

    same = [filter_and_correlate(logs, insider.lower()),
            filter_and_correlate(logs, f"  {insider}  ")]
    check(all(len(x) == len(c) for x in same), "A5 lower-case / extra spaces in the name still work")

    check(expect_error(lambda: filter_and_correlate(logs, "NOBODY0000"), "No activity found"),
          "A6 unknown employee -> friendly 'No activity found' error")
    check(expect_error(lambda: filter_and_correlate(logs, "   "), "choose an employee"),
          "A7 empty name -> friendly error")

    cat_logs = {k: v.assign(Username=v["Username"].astype("category")) for k, v in logs.items()}
    check(len(filter_and_correlate(cat_logs, insider)) == len(c),
          "A8 works when Username is the memory-saving 'category' type")

    broken = {"login": logs["login"].drop(columns=["PC"])}
    check(expect_error(lambda: filter_and_correlate(broken, insider), "missing column"),
          "A9 table with a missing column -> friendly error")

    info("Events per source for " + insider + ": " + str(summarize_by_source(c)))
    info("Events per source for " + normal + ": " + str(summarize_by_source(corr[normal])))

    # ---------------- B. timeline.py ----------------
    print("\nB. timeline.py  (sort oldest -> newest, number the events)")
    before = c.copy()
    tl = reconstruct_timeline(c)

    check(tl["Timestamp"].is_monotonic_increasing, "B1 timestamps never go backwards")
    check(list(tl["Event_ID"]) == list(range(1, len(tl) + 1)), "B2 Event_ID is exactly 1, 2, 3 ... N")
    check(list(tl.columns) == ["Event_ID"] + OUTPUT_COLUMNS, "B3 columns = Event_ID + the 7 standard columns")
    check(len(tl) == len(c) and row_fingerprint(tl) == row_fingerprint(c),
          "B4 same rows in, same rows out (nothing lost, changed or invented)")
    check(c.equals(before), "B5 the input table was not modified")

    shuffled = c.sample(frac=1.0, random_state=1).reset_index(drop=True)
    tl2 = reconstruct_timeline(shuffled)
    check(tl["Timestamp"].equals(tl2["Timestamp"]) and tl["Source"].equals(tl2["Source"]),
          "B6 shuffled input gives the same time/source order (predictable result)")

    # B7: the same-second tie rule, tested on tiny hand-made data
    t0 = pd.Timestamp("2010-05-05 22:00:00")
    rows = [  # deliberately in the WRONG order
        (t0, "email"), (t0, "web"), (t0, "login"), (t0, "usb"), (t0, "file"),
        (t0, "login"), (t0 - pd.Timedelta(seconds=1), "web"),
    ]
    tiny = pd.DataFrame({
        "Timestamp": [r[0] for r in rows], "Username": "X", "Source": [r[1] for r in rows],
        "Event_Type": ["a", "b", "Logon", "d", "e", "Logoff", "g"],
        "Details": "", "PC": "", "External": False})[OUTPUT_COLUMNS]
    got_order = list(reconstruct_timeline(tiny)["Source"])
    check(got_order == ["web", "login", "login", "usb", "web", "file", "email"],
          "B7 same-second rule: earlier first, then login > usb > web > file > email", str(got_order))
    got_types = list(reconstruct_timeline(tiny).query("Source == 'login'")["Event_Type"])
    check(got_types == ["Logon", "Logoff"], "B8 same source + same second keeps the original file order")

    check(expect_error(lambda: reconstruct_timeline(c.assign(Timestamp=c["Timestamp"].astype(str))),
                       "real dates"),
          "B9 text dates instead of real dates -> friendly error")
    check(expect_error(lambda: reconstruct_timeline(c.drop(columns=["Source"])), "missing column"),
          "B10 missing column -> friendly error")
    check(reconstruct_timeline(c.iloc[0:0]).empty, "B11 an empty table gives an empty timeline (no crash)")

    # ---------------- C. real-data story checks ----------------
    print("\nC. Does the timeline tell the real story?")
    s = timeline_summary(tl)
    info(f"{insider}: {s['n_events']:,} events | {s['first_event']} -> {s['last_event']} | "
         f"{s['n_active_days']} active days | busiest day {s['busiest_day']} ({s['busiest_day_events']} events)")

    if truth is not None:
        row = truth[truth["user"].astype(str).str.strip() == insider].iloc[0]
        start = pd.to_datetime(row.get("start"), errors="coerce")
        end = pd.to_datetime(row.get("end"), errors="coerce")
        if pd.notna(start) and pd.notna(end):
            end_incl = end + pd.Timedelta(days=1) if end == end.normalize() else end
            inside = tl[(tl["Timestamp"] >= start) & (tl["Timestamp"] < end_incl)]
            check(len(inside) > 0, "C1 the timeline has events inside the known attack window",
                  f"{start.date()} to {end.date()}: {len(inside):,} events")
            if len(inside):
                after_h = pd.to_datetime(inside["Timestamp"].dt.strftime("%H:%M"), format="%H:%M")
                lo = pd.to_datetime(config.WORK_START, format="%H:%M")
                hi = pd.to_datetime(config.WORK_END, format="%H:%M")
                n_after = int(((after_h < lo) | (after_h > hi)).sum())
                info(f"{n_after:,} of those events happened outside {config.WORK_START}-{config.WORK_END}")
                usb_n = int((inside["Source"] == "usb").sum())
                info(f"{usb_n:,} USB events in the attack window")
        else:
            info("Ground-truth dates could not be read; skipped C1.")
    else:
        info("No insiders_ground_truth.csv found; skipped C1.")

    check(set(tl["Source"].astype(str)) <= set(SOURCE_ORDER), "C2 every event comes from one of the 5 known sources")

    if args.save:
        out_dir = Path(config.BASE_DIR) / "reports"
        out_dir.mkdir(exist_ok=True)
        out = out_dir / f"timeline_{insider}.csv"
        tl.to_csv(out, index=False)
        info(f"Saved {out}  ({out.stat().st_size / 1e6:.1f} MB)")

    # ---------------- summary ----------------
    n_pass = sum(RESULTS)
    print(f"\n{n_pass} of {len(RESULTS)} checks passed.")
    if all(RESULTS):
        print("ALL CHECKS PASSED - Module 3 is good to go.")
        return 0
    print("SOME CHECKS FAILED - copy the [FAIL] lines and send them to me.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
