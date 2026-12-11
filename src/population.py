# population.py  --  load the WHOLE demo population in small batches of employees
#
# The real web log has about 15 million rows. Loading every employee at once can
# run out of memory, so training and evaluation load a few employees at a time,
# keep only small summaries (one row per employee-day), and throw the big table away.

from pathlib import Path

import pandas as pd

import config
from src.ingest import load_demo_logs


def demo_user_list():
    # every employee in the demo subset (read from logon.csv - everybody logs on)
    ucol = config.COLUMN_MAPS["login"]["username"]
    path = Path(config.DEMO_DIR) / config.LOG_FILES["login"]
    raw = pd.read_csv(path, usecols=[ucol], dtype=str)
    names = raw[ucol].astype(str).str.strip().str.split("/").str[-1]
    return sorted(names.unique())


def iter_event_batches(batch_size=100):
    # gives (batch number, number of batches, events table) for each group of employees
    users = demo_user_list()
    n_batches = (len(users) + batch_size - 1) // batch_size
    for i in range(n_batches):
        batch = users[i * batch_size:(i + 1) * batch_size]
        logs = load_demo_logs(users=batch)
        parts = [t for t in logs.values() if t is not None and len(t) > 0]
        events = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        yield i + 1, n_batches, events


# ---------------------------------------------------------------------------
# the "day table": one row per employee-day (small), built ONCE from the 18 million events
# ---------------------------------------------------------------------------
import json


def day_table_path():
    return Path(config.IFOREST_PATH).parent / "day_table.pkl"


def _signature():
    # settings that change the day table. If any of them changes, the saved table is out of date.
    sizes = {}
    for key in ("login", "web"):
        f = Path(config.DEMO_DIR) / config.LOG_FILES[key]
        sizes[key] = f.stat().st_size if f.exists() else 0
    return {"keywords": list(config.SUSPICIOUS_WEB_KEYWORDS), "work": [config.WORK_START, config.WORK_END],
            "points": [config.POINTS_AFTER_HOURS, config.POINTS_USB, config.POINTS_USB_AFTER_HOURS,
                       config.POINTS_SUSPICIOUS_WEB, config.POINTS_EXTERNAL_EMAIL,
                       config.MEDIUM_FROM, config.HIGH_FROM, bool(config.ENABLE_EXTRA_RULES)],
            "file_sizes": sizes}


def build_day_table(batch_size=100):
    # Columns: Username, Date, the 12 company-wide numbers, the 11 personal numbers,
    # and rule_high / rule_med_plus (did any event that day reach rule level High / Medium+).
    from src.risk_ml import featurize_days, score_rules       # imported here to avoid a circular import

    tables, n_events = [], 0
    for number, total, events in iter_event_batches(batch_size):
        if len(events) == 0:
            continue
        n_events += len(events)
        events["Username"] = events["Username"].astype(str)
        scored = score_rules(events, with_reasons=False)
        days = featurize_days(events)
        flags = pd.DataFrame({
            "Username": scored["Username"].to_numpy(),
            "Date": scored["Timestamp"].dt.normalize().to_numpy(),
            "rule_high": (scored["Risk_Level"] == "High").to_numpy(),
            "rule_med_plus": (scored["Risk_Level"] != "Low").to_numpy(),
        }).groupby(["Username", "Date"], as_index=False).any()
        tables.append(days.merge(flags, on=["Username", "Date"], how="left"))
        print("  batch " + str(number) + " of " + str(total) + " done  (" + format(n_events, ",") + " events so far)")
        del events, scored

    table = pd.concat(tables, ignore_index=True)
    print("  " + format(n_events, ",") + " events -> " + format(len(table), ",") + " employee-days, "
          + str(table["Username"].nunique()) + " employees")
    return table


def load_or_build_day_table(batch_size=100, rebuild=False):
    # Reads the saved day table, or builds it (slow, once). Rebuilds by itself if the keywords,
    # work hours, rule points or demo files changed since it was built.
    path = day_table_path()
    sig_path = path.with_suffix(".json")
    if path.exists() and sig_path.exists() and not rebuild:
        try:
            if json.loads(sig_path.read_text()) == json.loads(json.dumps(_signature())):
                print("Using the saved day table " + str(path))
                return pd.read_pickle(path)
            print("Settings or data changed since the day table was built - rebuilding it.")
        except Exception:
            print("Saved day table could not be read - rebuilding it.")

    print("Building the day table from the demo logs a few employees at a time (slow, done only once)...")
    table = build_day_table(batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_pickle(path)
    sig_path.write_text(json.dumps(_signature()))
    print("Saved " + str(path))
    return table
