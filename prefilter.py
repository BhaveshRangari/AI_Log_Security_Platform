
"""
prefilter.py  --  ONE-TIME demo-subset builder

Run from the project folder:
    python prefilter.py                       (uses data/raw/)
    python prefilter.py --raw-dir "D:/BE_Project/r4.2"
    python prefilter.py --check-only          (just inspect headers, write nothing)

What it does (plain words)
--------------------------
Your raw CERT files are many GB - far too big for a live demo. This script
picks a small group of employees:
    * ALL the confirmed malicious users (about 70 in r4.2)
    * N random normal users (default 200)
and copies ONLY their rows into small files in data/demo/. It also:
    * drops the huge 'content' text columns (not needed)
    * shortens web addresses to just the website name (saves lots of space)
    * saves the ground-truth list (for the evaluation report ONLY - the live
      pipeline never reads it) and a users.csv with names/roles from LDAP.

It reads the big files in chunks, so it does not need much RAM, but the web
file (http.csv) can take 10-20 minutes. Run it once, then forget it.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

import config

def clean_users(series: pd.Series) -> pd.Series:
    """'DTAA/LAP0338' -> 'LAP0338' (same cleaning as src/ingest.py)."""
    return series.astype(str).str.strip().str.rsplit("/", n=1).str[-1]


# --------------------------------------------------------------------------
# Step 1: check that the 5 files exist and have the columns we expect
# --------------------------------------------------------------------------
def check_headers(raw_dir: Path) -> bool:
    ok = True
    print("\n[1/5] Checking the 5 log files...")
    for log_type, fname in config.LOG_FILES.items():
        path = raw_dir / fname
        if not path.exists():
            print(f"  MISSING  {path}")
            ok = False
            continue
        header = list(pd.read_csv(path, nrows=0).columns)
        needed = set(config.COLUMN_MAPS[log_type].values())
        missing = sorted(needed - set(header))
        status = "OK     " if not missing else "PROBLEM"
        print(f"  {status}  {fname}: {header}")
        if missing:
            print(f"           -> columns not found: {missing}. Edit COLUMN_MAPS['{log_type}'] in config.py")
            ok = False
    return ok


# --------------------------------------------------------------------------
# Step 2: find the ground-truth malicious users
# --------------------------------------------------------------------------
def load_insiders(raw_dir: Path):
    """Return DataFrame[user, scenario, start, end] for r4.2, or None if not found."""
    # 2a. insiders.csv (the usual case)
    candidates = [raw_dir / "insiders.csv", raw_dir / "answers" / "insiders.csv"]
    found = next((p for p in candidates if p.exists()), None) or next(raw_dir.rglob("insiders.csv"), None)
    if found is not None:
        print(f"  Found ground truth: {found}")
        df = pd.read_csv(found, dtype=str)
        df.columns = [c.strip().lower() for c in df.columns]
        print(f"  Columns: {list(df.columns)}")
        user_col = next((c for c in ("user", "user_id", "userid", "username") if c in df.columns), None)
        if user_col is None:
            sys.exit("  insiders.csv has no user column I recognise. Open it and tell me its header.")
        if "dataset" in df.columns:      # the file mixes several CERT releases
            df = df[df["dataset"].astype(str).str.strip().isin([config.DATASET_VERSION, config.DATASET_VERSION + "0"])]
        if df.empty:
            sys.exit(f"  No rows for dataset {config.DATASET_VERSION} in insiders.csv.")
        out = pd.DataFrame({
            "user": clean_users(df[user_col]),
            "scenario": df["scenario"] if "scenario" in df.columns else "",
            "start": pd.to_datetime(df["start"], errors="coerce") if "start" in df.columns else pd.NaT,
            "end": pd.to_datetime(df["end"], errors="coerce") if "end" in df.columns else pd.NaT,
        })
        return out.drop_duplicates("user").reset_index(drop=True)

    # 2b. fallback: answers/r4.2-<scenario>-<USER>.csv  (one small file per insider)
    pattern = re.compile(r"r4\.2-(\d)-([A-Za-z0-9]+)\.csv$")
    rows = []
    for p in raw_dir.rglob("r4.2-*-*.csv"):
        m = pattern.search(p.name)
        if m:
            rows.append({"user": m.group(2), "scenario": m.group(1), "start": pd.NaT, "end": pd.NaT})
    if rows:
        print(f"  insiders.csv not found, but found {len(rows)} per-insider answer files; using those.")
        return pd.DataFrame(rows).drop_duplicates("user").reset_index(drop=True)
    return None


# --------------------------------------------------------------------------
# Step 3/4: choose users, then copy their rows
# --------------------------------------------------------------------------
def all_users_in_logon(raw_dir: Path, chunksize: int) -> set:
    col = config.COLUMN_MAPS["login"]["username"]
    users = set()
    for chunk in pd.read_csv(raw_dir / config.LOG_FILES["login"], usecols=[col], dtype=str, chunksize=chunksize):
        users.update(clean_users(chunk[col]).unique())
    return users


def filter_file(src: Path, dst: Path, log_type: str, keep: set, chunksize: int) -> None:
    cm = config.COLUMN_MAPS[log_type]
    usecols = list(dict.fromkeys(cm.values()))          # drops 'content' automatically
    ucol = cm["username"]
    scanned = kept = 0
    first = True
    for chunk in pd.read_csv(src, usecols=usecols, dtype=str, chunksize=chunksize):
        scanned += len(chunk)
        chunk[ucol] = clean_users(chunk[ucol])
        chunk = chunk[chunk[ucol].isin(keep)]
        if log_type == "web" and not chunk.empty:        # keep only the website name
            u = cm["url"]
            chunk[u] = (chunk[u].fillna("").str.replace(r"^https?://", "", regex=True)
                        .str.split("/").str[0].str.slice(0, 100))
        kept += len(chunk)
        chunk.to_csv(dst, mode="w" if first else "a", header=first, index=False)
        first = False
        print(f"    {scanned:>12,} rows scanned, {kept:>9,} kept", end="\r")
    if first:                                            # nothing matched: still write a header
        pd.DataFrame(columns=usecols).to_csv(dst, index=False)
    print(f"    {scanned:>12,} rows scanned, {kept:>9,} kept   -> {dst.name}")


def build_users_table(raw_dir: Path, keep: set) -> pd.DataFrame:
    """users.csv: user, employee_name, role, department, team (from the LDAP snapshots)."""
    base = pd.DataFrame({"user": sorted(keep)})
    ldap_dir = raw_dir / "LDAP"
    files = sorted(ldap_dir.glob("*.csv")) if ldap_dir.is_dir() else []
    if not files:
        print("  (no LDAP folder found - users.csv will contain IDs only)")
        return base
    snaps = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    snaps.columns = [c.strip().lower() for c in snaps.columns]
    snaps = snaps.drop_duplicates("user_id", keep="last").rename(columns={"user_id": "user"})
    wanted = [c for c in ("user", "employee_name", "role", "department", "team") if c in snaps.columns]
    return base.merge(snaps[wanted], on="user", how="left")


def main():
    ap = argparse.ArgumentParser(description="Build the small demo subset from the raw CERT files.")
    ap.add_argument("--raw-dir", default=str(config.RAW_DIR))
    ap.add_argument("--out-dir", default=str(config.DEMO_DIR))
    ap.add_argument("--normal-users", type=int, default=config.N_NORMAL_USERS)
    ap.add_argument("--chunksize", type=int, default=1_000_000)
    ap.add_argument("--check-only", action="store_true", help="only inspect headers / ground truth")
    ap.add_argument("--no-labels", action="store_true",
                    help="continue WITHOUT insiders.csv (random users only; no evaluation possible)")
    args = ap.parse_args()
    raw_dir, out_dir = Path(args.raw_dir), Path(args.out_dir)

    if not check_headers(raw_dir):
        sys.exit("\nFix the problems above, then run again.")

    print("\n[2/5] Looking for the ground-truth insider list...")
    insiders = load_insiders(raw_dir)
    if insiders is None:
        print("  NOT FOUND. Download the 'answers' folder (it contains insiders.csv) from the official\n"
              "  CMU KiltHub page (see README), put it inside your raw folder, and run again.\n"
              "  Or add --no-labels to build a demo with random users only.")
        if not args.no_labels:
            sys.exit(1)
    else:
        print(f"  {len(insiders)} malicious users for r4.2.")
    if args.check_only:
        print("\n--check-only given: stopping here. Nothing written.")
        return

    print("\n[3/5] Choosing users...")
    pool = all_users_in_logon(raw_dir, args.chunksize)
    bad = set(insiders["user"]) if insiders is not None else set()
    missing = bad - pool
    if missing:
        print(f"  Warning: {len(missing)} insiders never appear in logon.csv: {sorted(missing)[:5]}...")
    bad &= pool
    normal_pool = sorted(pool - bad)
    n = min(args.normal_users, len(normal_pool))
    normal = set(pd.Series(normal_pool).sample(n=n, random_state=config.RANDOM_SEED))
    keep = bad | normal
    print(f"  {len(bad)} malicious + {len(normal)} normal = {len(keep)} users")

    print("\n[4/5] Copying only those users' rows (this is the slow part)...")
    out_dir.mkdir(parents=True, exist_ok=True)
    for log_type, fname in config.LOG_FILES.items():
        print(f"  {fname}")
        filter_file(raw_dir / fname, out_dir / fname, log_type, keep, args.chunksize)

    print("\n[5/5] Writing users.csv and ground truth...")
    build_users_table(raw_dir, keep).to_csv(out_dir / "users.csv", index=False)
    if insiders is not None:
        insiders[insiders["user"].isin(bad)].to_csv(out_dir / "insiders_ground_truth.csv", index=False)
    print(f"\nDone. Demo data is in {out_dir}\nModule 1 finished. Next: Module 2 (ingest.py)")


if __name__ == "__main__":
    main()
