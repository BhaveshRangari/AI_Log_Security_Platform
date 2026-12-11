# timeline.py  (Module 3, part 2)
#
# This file puts one employee's events in time order (oldest first) and
# gives every event a number: Event_ID = 1, 2, 3, ...
# A sorted list shows WHAT HAPPENED AND IN WHICH ORDER, which is the main
# question in a forensic investigation.
#
# Rule for events that happen in the same second:
#   - different sources: login first, then usb, web, file, email
#   - same source: keep the order from the original file

import pandas as pd

import config
from src.ingest import OUTPUT_COLUMNS

SOURCE_ORDER = list(config.LOG_FILES)     # ["login", "usb", "web", "file", "email"]


def reconstruct_timeline(correlated_df):
    # check the columns and the date type first
    missing = [c for c in OUTPUT_COLUMNS if c not in correlated_df.columns]
    if len(missing) > 0:
        raise ValueError("Cannot build a timeline: missing column(s) " + str(missing) + ".")
    if not pd.api.types.is_datetime64_any_dtype(correlated_df["Timestamp"]):
        raise ValueError("The 'Timestamp' column must hold real dates (made by ingest.py), not text.")

    df = correlated_df[OUTPUT_COLUMNS].copy()      # copy, so the original table is not changed

    # a helper number for the same-second rule: login=0, usb=1, web=2, file=3, email=4
    order_number = {}
    for i, name in enumerate(SOURCE_ORDER):
        order_number[name] = i
    df["_order"] = df["Source"].astype(str).map(order_number).fillna(len(SOURCE_ORDER)).astype(int)

    # sort by time, then by the helper number ("stable" keeps the file order for exact ties)
    df = df.sort_values(["Timestamp", "_order"], kind="stable")
    df = df.drop(columns="_order").reset_index(drop=True)

    df.insert(0, "Event_ID", range(1, len(df) + 1))
    return df


def timeline_summary(timeline_df):
    # a few headline facts about a timeline
    if timeline_df is None or timeline_df.empty:
        return {"n_events": 0}

    times = timeline_df["Timestamp"]
    events_per_day = times.dt.normalize().value_counts()

    by_source = {}
    for source, number in timeline_df["Source"].astype(str).value_counts().items():
        by_source[str(source)] = int(number)

    return {
        "n_events": int(len(timeline_df)),
        "first_event": times.min(),
        "last_event": times.max(),
        "n_active_days": int(len(events_per_day)),
        "events_by_source": by_source,
        "busiest_day": events_per_day.idxmax().date(),
        "busiest_day_events": int(events_per_day.max()),
    }
