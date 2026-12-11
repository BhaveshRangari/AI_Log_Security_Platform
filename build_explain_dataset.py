# build_explain_dataset.py  --  BUILD THE TRAINING MATERIAL FOR THE EXPLAINER MODEL (Phase 2)
#
#     python build_explain_dataset.py                      (about 1800 employee-days)
#     python build_explain_dataset.py --n 600              (a small test run first)
#     python build_explain_dataset.py --max-chunk 0        (no chunk files)
#
# What it does, in plain words
#   1. Takes the saved day table and the saved Isolation Forest (nothing is retrained).
#   2. Splits the EMPLOYEES 80/10/10 into train / dev / test. One person is never in two splits.
#   3. From each split it samples employee-days of five kinds (strata):
#        malicious_day    20%  exact malicious days of the answer key (only used to PICK days)
#        both_signals     30%  rules High AND forest unusual
#        one_signal       20%  exactly one of the two
#        unflagged_busy   15%  neither flagged, but a busy day
#        unflagged_quiet  15%  neither flagged, a quiet day
#   4. Builds an evidence packet for each day (src/evidence.py) and writes it to a file.
#   5. Writes chunk files of 40 packets, ready to paste into Claude chats (the "teacher" step).
#
# The answer key is used for TWO things only: choosing which days to sample, and spreading the
# insiders evenly over train/dev/test. It never goes into a packet or into a chunk file.
# The strata names are saved in a separate file (strata.csv) that the training never reads.
#
# Running it twice with the same settings gives the same days (fixed random seed).
#
# Output (data\explain\):
#   packets_train.jsonl  packets_dev.jsonl  packets_test.jsonl   one {"id", "packet"} per line
#   strata.csv           id, split, stratum, user, date          (for the report only)
#   split_report.txt     counts per split and stratum
#   chunks\chunk_001.txt ...                                      (40 packets each)

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.evidence import build_packet, packet_to_prompt
from src.ingest import load_demo_logs
from src.population import load_or_build_day_table
from src.risk_ml import predict_isolation_forest, score_rules

STRATA_SHARE = {
    "malicious_day": 0.20,
    "both_signals": 0.30,
    "one_signal": 0.20,
    "unflagged_busy": 0.15,
    "unflagged_quiet": 0.15,
}
SPLIT_SHARE = {"train": 0.80, "dev": 0.10, "test": 0.10}


def ns(series):
    # dates as datetime64[ns] so that merges between tables always match
    return pd.to_datetime(series).dt.normalize().astype("datetime64[ns]")


# ---------------------------------------------------------------------------
# answer key (used ONLY for picking days and spreading insiders over the splits)
# ---------------------------------------------------------------------------
def load_insider_users(demo):
    path = demo / "insiders_ground_truth.csv"
    if not path.exists():
        print("  (no insiders_ground_truth.csv: insiders will not be spread evenly over the splits)")
        return set()
    t = pd.read_csv(path, dtype=str)
    return set(t["user"].str.strip().str.upper())


def load_malicious_days(demo):
    # exact malicious days under the insider's OWN account (same rule as evaluate_subset.py)
    path = demo / "malicious_events_ground_truth.csv"
    if not path.exists():
        print("  (no malicious_events_ground_truth.csv: run  python check_dataset.py  first to get the exact days;\n"
              "   continuing WITHOUT the malicious_day stratum)")
        return pd.DataFrame(columns=["Username", "Date"])
    mal = pd.read_csv(path, dtype={"Username": str})
    if "own_account" in mal.columns:
        mal = mal[mal["own_account"].astype(str).str.lower() == "true"]
    mal["Username"] = mal["Username"].astype(str).str.strip().str.upper()
    mal["Date"] = ns(mal["Timestamp"])
    return mal[["Username", "Date"]].drop_duplicates()


# ---------------------------------------------------------------------------
# step 1: split employees, label every day with its stratum
# ---------------------------------------------------------------------------
def assign_splits(users, insiders, rng):
    # insiders and normal employees are split separately, so every split gets both kinds
    split_of = {}
    for group in (sorted(u for u in users if u in insiders), sorted(u for u in users if u not in insiders)):
        order = list(rng.permutation(group))
        n = len(order)
        n_train = int(round(SPLIT_SHARE["train"] * n))
        n_dev = int(round(SPLIT_SHARE["dev"] * n))
        for i, user in enumerate(order):
            split_of[str(user)] = "train" if i < n_train else ("dev" if i < n_train + n_dev else "test")
    return split_of


def label_strata(days, mal_days):
    days = days.merge(mal_days.assign(is_mal=True), on=["Username", "Date"], how="left")
    days["is_mal"] = days["is_mal"].fillna(False).astype(bool)
    rule = days["rule_high"].fillna(False).astype(bool)
    ml = days["ml_anomaly"].astype(bool)

    stratum = np.where(days["is_mal"], "malicious_day",
              np.where(rule & ml, "both_signals",
              np.where(rule | ml, "one_signal", "unflagged")))
    days["stratum"] = stratum

    # split the unflagged days into busy (top quarter by events) and quiet (bottom half)
    unflagged = days["stratum"] == "unflagged"
    if unflagged.any():
        busy_limit = days.loc[unflagged, "n_events"].quantile(0.75)
        quiet_limit = days.loc[unflagged, "n_events"].quantile(0.50)
        days.loc[unflagged & (days["n_events"] >= busy_limit), "stratum"] = "unflagged_busy"
        days.loc[unflagged & (days["n_events"] <= quiet_limit), "stratum"] = "unflagged_quiet"
    return days


# ---------------------------------------------------------------------------
# step 2: sample the days
# ---------------------------------------------------------------------------
def sample_days(days, split_of, n_total, per_employee_cap, rng):
    days = days.copy()
    days["split"] = days["Username"].map(split_of)
    picked, shortfalls = [], []
    for split, split_share in SPLIT_SHARE.items():
        for stratum, share in STRATA_SHARE.items():
            quota = int(round(n_total * share * split_share))
            pool = days[(days["split"] == split) & (days["stratum"] == stratum)]
            pool = pool.iloc[rng.permutation(len(pool))]                      # shuffle
            pool = pool[pool.groupby("Username").cumcount() < per_employee_cap]   # no employee dominates
            take = pool.head(quota)
            if len(take) < quota:
                shortfalls.append((split, stratum, quota, len(take)))
            picked.append(take)
    return pd.concat(picked, ignore_index=True), shortfalls


# ---------------------------------------------------------------------------
# step 3: build one packet per sampled day (employees are loaded in batches)
# ---------------------------------------------------------------------------
def build_all_packets(sample, days, users_df, batch_size):
    day_index = days.drop_duplicates(["Username", "Date"]).set_index(["Username", "Date"])
    days_by_user = {u: g for u, g in days.groupby("Username")}
    meta = {(r.Username, r.Date): (r.split, r.stratum) for r in sample.itertuples()}

    users = sorted(sample["Username"].unique())
    records = []
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        print("  loading logs for employees " + str(start + 1) + "-" + str(start + len(batch)) + " of " + str(len(users)) + " ...")
        logs = load_demo_logs(users=batch)
        parts = [t for t in logs.values() if t is not None and len(t) > 0]
        if not parts:
            continue
        events = pd.concat(parts, ignore_index=True)
        events["Username"] = events["Username"].astype(str).str.strip().str.upper()
        events["Date"] = ns(events["Timestamp"])

        wanted = sample.loc[sample["Username"].isin(batch), ["Username", "Date"]]
        events = events.merge(wanted, on=["Username", "Date"], how="inner")     # only the sampled days
        events = score_rules(events)                                             # rules are per event, so this is fine

        for (user, date), day_events in events.groupby(["Username", "Date"]):
            try:
                packet = build_packet(user, date, day_index.loc[(user, date)], day_events, days_by_user[user], users_df)
            except Exception as e:                                              # one bad day must not stop the run
                print("    skipped " + user + " " + str(date.date()) + ": " + str(e)[:80])
                continue
            split, stratum = meta[(user, date)]
            records.append({"id": user + "_" + date.strftime("%Y%m%d"), "split": split, "stratum": stratum,
                            "user": user, "date": date.strftime("%Y-%m-%d"), "packet": packet})
    return records


# ---------------------------------------------------------------------------
# step 4: write everything
# ---------------------------------------------------------------------------
def write_outputs(records, shortfalls, skipped, out_dir, max_chunk, rng, split_of, insiders, n_target):
    out_dir.mkdir(parents=True, exist_ok=True)

    # the three split files (packets only; no stratum, no label)
    for split in SPLIT_SHARE:
        with open(out_dir / ("packets_" + split + ".jsonl"), "w", encoding="utf-8") as f:
            for r in records:
                if r["split"] == split:
                    f.write(json.dumps({"id": r["id"], "packet": r["packet"]}, ensure_ascii=False, default=str) + "\n")

    # strata.csv: for the report only
    pd.DataFrame([{k: r[k] for k in ("id", "split", "stratum", "user", "date")} for r in records]) \
        .to_csv(out_dir / "strata.csv", index=False)

    # safety check: nobody is in two splits
    users_by_split = {s: {r["user"] for r in records if r["split"] == s} for s in SPLIT_SHARE}
    for a in SPLIT_SHARE:
        for b in SPLIT_SHARE:
            if a < b:
                assert not (users_by_split[a] & users_by_split[b]), "an employee appears in two splits: " + a + " and " + b

    # chunk files: all splits mixed and shuffled, so stopping early still leaves a balanced set
    n_chunks = 0
    if max_chunk and max_chunk > 0:
        chunk_dir = out_dir / "chunks"
        chunk_dir.mkdir(exist_ok=True)
        order = rng.permutation(len(records))
        for c in range(0, len(order), max_chunk):
            blocks = []
            for i in order[c:c + max_chunk]:
                r = records[int(i)]
                blocks.append("[PACKET id=" + r["id"] + "]\n" + packet_to_prompt(r["packet"]) + "\n[END]")
            n_chunks += 1
            (chunk_dir / ("chunk_" + format(n_chunks, "03d") + ".txt")).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")

    # report
    df = pd.DataFrame([{k: r[k] for k in ("split", "stratum", "user")} for r in records])
    words = [len(packet_to_prompt(r["packet"]).split()) for r in records]
    lines = ["Explainer dataset report", "Target: " + str(n_target) + " employee-days | built: " + str(len(records)) + " | skipped: " + str(skipped),
             "Packet size: average " + str(int(np.mean(words))) + " words, longest " + str(max(words)) + " words", "",
             "EMPLOYEES AND DAYS PER SPLIT",
             format("split", "8") + format("employees", ">10") + format("insiders", ">10") + format("days", ">8")]
    for split in SPLIT_SHARE:
        members = [u for u, s in split_of.items() if s == split]
        lines.append(format(split, "8") + format(len(members), ">10") + format(sum(1 for u in members if u in insiders), ">10")
                     + format(int((df["split"] == split).sum()), ">8"))
    lines += ["", "DAYS PER STRATUM AND SPLIT",
              format("stratum", "18") + "".join(format(s, ">8") for s in SPLIT_SHARE) + format("total", ">8")]
    for stratum in STRATA_SHARE:
        row = [int(((df["split"] == s) & (df["stratum"] == stratum)).sum()) for s in SPLIT_SHARE]
        lines.append(format(stratum, "18") + "".join(format(v, ">8") for v in row) + format(sum(row), ">8"))
    if shortfalls:
        lines += ["", "NOT ENOUGH DAYS AVAILABLE (wanted -> got):"]
        for split, stratum, want, got in shortfalls:
            lines.append("  " + split + " / " + stratum + ": " + str(want) + " -> " + str(got))
    lines += ["", "Chunk files written: " + str(n_chunks) + " (" + str(max_chunk) + " packets each)" if n_chunks else "", "",
              "The answer key was used only to choose days and to spread insiders over the splits."]
    (out_dir / "split_report.txt").write_text("\n".join(lines), encoding="utf-8")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1800, help="how many employee-days to build in total")
    ap.add_argument("--max-chunk", type=int, default=40, help="packets per chunk file (0 = no chunk files)")
    ap.add_argument("--batch-size", type=int, default=50, help="employees loaded at a time")
    ap.add_argument("--max-per-employee", type=int, default=6, help="most days taken from one employee per stratum")
    ap.add_argument("--out-dir", default=str(Path(config.BASE_DIR) / "data" / "explain"))
    args = ap.parse_args()

    demo = Path(config.DEMO_DIR)
    rng = np.random.default_rng(config.RANDOM_SEED)

    print("[1/5] Loading the day table and scoring it with the saved forest...")
    table = load_or_build_day_table()
    table["Username"] = table["Username"].astype(str).str.strip().str.upper()
    table["Date"] = ns(table["Date"])
    days = predict_isolation_forest(table)

    print("[2/5] Splitting employees 80/10/10 and labelling the days...")
    insiders = load_insider_users(demo)
    split_of = assign_splits(set(days["Username"]), insiders, rng)
    days = label_strata(days, load_malicious_days(demo))

    print("[3/5] Sampling about " + str(args.n) + " days...")
    sample, shortfalls = sample_days(days, split_of, args.n, args.max_per_employee, rng)
    print("  sampled " + str(len(sample)) + " days from " + str(sample["Username"].nunique()) + " employees")

    print("[4/5] Building the evidence packets (reads the logs in batches; may take a while)...")
    users_path = demo / "users.csv"
    users_df = pd.read_csv(users_path, dtype=str) if users_path.exists() else None
    records = build_all_packets(sample, days, users_df, args.batch_size)
    skipped = len(sample) - len(records)

    print("[5/5] Writing files...")
    lines = write_outputs(records, shortfalls, skipped, Path(args.out_dir), args.max_chunk, rng, split_of, insiders, args.n)
    print("\n" + "\n".join(lines))
    print("\nDone. Files are in " + str(args.out_dir))
    print("Next: paste chunk files into Claude chats with the teacher prompt (Phase 3).")


if __name__ == "__main__":
    main()
