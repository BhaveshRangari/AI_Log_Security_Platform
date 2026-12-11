"""
src/ingest.py  --  PARSING & NORMALIZATION

The problem this solves
-----------------------
Our 5 log files all look different (logon.csv has 5 columns, email.csv has 11).
Before we can build ONE timeline we must convert them into ONE common shape.

Every row, from every file, becomes:

    Timestamp | Username | Event_Type | Source | Details | PC | External

  Timestamp  - when it happened (a real date-time, so we can sort it)
  Username   - who did it (e.g. "LAP0338")
  Event_Type - Logon / Logoff / Connect / Disconnect / Visit / Access / Sent
  Source     - which file it came from: login, usb, web, file, email
  Details    - one human-readable sentence ("Visited wikileaks.org")
  PC         - which computer (helper column, used by the ML features)
  External   - True if an e-mail went outside the company (helper column)

(PC and External are 2 helper columns added on top of the roadmap's 5.)
"""

import re
from pathlib import Path

import pandas as pd

import config

OUTPUT_COLUMNS = ["Timestamp", "Username", "Event_Type", "Source", "Details", "PC", "External"]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _clean_usernames(series: pd.Series) -> pd.Series:
    """Make usernames uniform: strip spaces and remove any 'DOMAIN/' prefix.
    ("DTAA/LAP0338" -> "LAP0338"; already-short IDs are left alone.)"""
    return series.astype(str).str.strip().str.rsplit("/", n=1).str[-1]


def _normalize_chunk(chunk: pd.DataFrame, log_type: str, cm: dict) -> pd.DataFrame:
    """Convert ONE chunk of raw rows into the standard shape.
    `cm` is the column_map: standard role -> real column name in the file."""
    out = pd.DataFrame(index=chunk.index)
    out["Timestamp"] = pd.to_datetime(
        chunk[cm["timestamp"]], format=config.TIMESTAMP_FORMAT, errors="coerce"
    )
    out["Username"] = _clean_usernames(chunk[cm["username"]])
    out["Source"] = log_type
    out["PC"] = chunk[cm["pc"]].fillna("") if "pc" in cm else ""
    out["External"] = False

    if log_type in ("login", "usb"):
        # These files already say what happened (Logon, Connect, ...)
        activity = chunk[cm["activity"]].fillna("Unknown")
        out["Event_Type"] = activity
        verb = {"login": "Computer", "usb": "USB device"}[log_type]
        out["Details"] = verb + " " + activity.str.lower() + " on " + out["PC"]

    elif log_type == "web":
        out["Event_Type"] = "Visit"
        out["Details"] = "Visited " + chunk[cm["url"]].fillna("").str.slice(0, 150)

    elif log_type == "file":
        out["Event_Type"] = "Access"
        out["Details"] = "Accessed file " + chunk[cm["filename"]].fillna("").str.slice(0, 150)

    elif log_type == "email":
        out["Event_Type"] = "Sent"
        to = chunk[cm["to"]].fillna("")
        cc = chunk[cm["cc"]].fillna("") if "cc" in cm else ""
        bcc = chunk[cm["bcc"]].fillna("") if "bcc" in cm else ""
        att = chunk[cm["attachments"]].fillna("") if "attachments" in cm else ""
        size = chunk[cm["size"]].fillna("?") if "size" in cm else "?"

        details = "Email to " + to.str.slice(0, 100)
        if "attachments" in cm:
            details = details + (" | attachments: " + att.str.slice(0, 100)).where(att != "", "")
        details = details + " (" + size + " bytes)"
        out["Details"] = details

        # "External" = at least one recipient whose domain is NOT the company's.
        # The pattern finds an "@" that is NOT followed by  dtaa.com  + (; or end).
        recipients = to + ";" + cc + ";" + bcc
        pattern = r"@(?!" + re.escape(config.COMPANY_EMAIL_DOMAIN) + r"(?:;|\s|$))"
        out["External"] = recipients.str.contains(pattern, case=False, regex=True)

    else:
        raise ValueError(f"Unknown log_type '{log_type}'. Use one of: {list(config.LOG_FILES)}")

    return out[OUTPUT_COLUMNS]


# --------------------------------------------------------------------------
# main function (locked interface from the roadmap, + optional `users` filter)
# --------------------------------------------------------------------------
def normalize_log(filepath, log_type: str, column_map: dict,
                  chunksize: int = None, users=None) -> pd.DataFrame:
    """
    Read one raw log file and return it in the standard shape.

    filepath   - path to the CSV
    log_type   - "login" | "usb" | "web" | "file" | "email"
    column_map - which raw column plays which role (never hard-coded here)
    chunksize  - read this many rows at a time (memory-safe for huge files).
                 None = read the whole file in one go.
    users      - optional list of usernames. If given, rows of everybody else
                 are thrown away AS SOON AS each chunk is read, so memory stays small.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Log file not found: {filepath}")

    wanted = set(users) if users is not None else None
    needed_cols = list(dict.fromkeys(column_map.values()))

    # Fail early with a friendly message if the header is not what we expect.
    header = pd.read_csv(filepath, nrows=0).columns
    missing = [c for c in needed_cols if c not in header]
    if missing:
        raise ValueError(
            f"{filepath.name}: expected column(s) {missing} but the file has {list(header)}. "
            f"Fix the COLUMN_MAPS['{log_type}'] entry in config.py."
        )

    # dtype=str: read everything as text first; avoids surprise number conversions.
    reader = pd.read_csv(filepath, usecols=needed_cols, dtype=str, chunksize=chunksize)
    if chunksize is None:
        reader = [reader]          # make a single DataFrame behave like a list of chunks

    parts = []
    for chunk in reader:
        if wanted is not None:     # keep only the requested people BEFORE heavy work
            keep = _clean_usernames(chunk[column_map["username"]]).isin(wanted)
            chunk = chunk[keep]
            if chunk.empty:
                continue
        parts.append(_normalize_chunk(chunk, log_type, column_map))

    if not parts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = pd.concat(parts, ignore_index=True)
    return df.dropna(subset=["Timestamp"]).reset_index(drop=True)  # drop unreadable dates


# --------------------------------------------------------------------------
# convenience loaders for the demo subset
# --------------------------------------------------------------------------
def load_demo_logs(demo_dir=None, users=None, chunksize=None) -> dict:
    """Load all 5 demo files -> dict like {"login": df, "usb": df, ...}.
    Pass users=[...] to load only those employees (fast; used by the app)."""
    demo_dir = Path(demo_dir or config.DEMO_DIR)
    chunksize = chunksize or config.CHUNKSIZE
    logs = {}
    for log_type, fname in config.LOG_FILES.items():
        path = demo_dir / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Demo file {path} is missing. Run  python scripts/prefilter.py  first "
                f"(or scripts/make_sample_data.py for practice data)."
            )
        logs[log_type] = normalize_log(path, log_type, config.COLUMN_MAPS[log_type],
                                       chunksize=chunksize, users=users)
    return logs


def load_all_events(demo_dir=None) -> pd.DataFrame:
    """Load ALL demo users, all 5 sources, as one big table (for training/evaluation).
    Text columns are converted to 'category' type to save memory."""
    logs = load_demo_logs(demo_dir)
    big = pd.concat(list(logs.values()), ignore_index=True)
    for col in ["Username", "Event_Type", "Source", "PC"]:
        big[col] = big[col].astype("category")
    return big


if __name__ == "__main__":
    # Quick self-test. Run from the project root with:   python -m src.ingest
    demo = load_demo_logs(users=None, chunksize=100_000)
    for name, frame in demo.items():
        print(f"{name:6s} -> {len(frame):>9,} rows")
