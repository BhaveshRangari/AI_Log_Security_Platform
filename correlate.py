# correlate.py  (Module 3, part 1)
#
# Our logs come in five separate tables: login, usb, web, file, email.
# For an investigation we only care about ONE employee, so this file:
#   1. looks in all five tables,
#   2. keeps only the rows of that employee,
#   3. joins them into one table.
# The rows are not sorted here. Sorting is done in timeline.py.

import pandas as pd

from src.ingest import OUTPUT_COLUMNS


def filter_and_correlate(normalized_logs, username):
    # normalized_logs is a dictionary like {"login": table, "usb": table, ...}
    if not isinstance(normalized_logs, dict):
        raise ValueError("normalized_logs must be a dict like {'login': df, 'usb': df, ...}.")

    # clean the name the user typed (spaces, small letters)
    if username is None:
        username = ""
    username = str(username).strip()
    if username == "":
        raise ValueError("Please choose an employee to investigate.")
    target = username.upper()

    parts = []
    for log_type, table in normalized_logs.items():
        # skip a source that has no data
        if table is None or table.empty:
            continue

        # every table must have the standard columns made by ingest.py
        missing = [c for c in OUTPUT_COLUMNS if c not in table.columns]
        if len(missing) > 0:
            raise ValueError("The '" + log_type + "' table is missing column(s) " + str(missing)
                             + ". It must come from ingest.normalize_log().")

        # True for the rows that belong to this employee (ignoring capital letters and spaces)
        names = table["Username"].astype(str).str.strip().str.upper()
        rows = table[names == target][OUTPUT_COLUMNS]

        if len(rows) > 0:
            parts.append(rows)

    if len(parts) == 0:
        raise ValueError("No activity found for '" + username + "' in any of the "
                         + str(len(normalized_logs)) + " log files. "
                         "Check the spelling, or pick a name from the list.")

    # put all the pieces under each other to make one table
    return pd.concat(parts, ignore_index=True)


def summarize_by_source(correlated_df):
    # counts the events per source, for example {"login": 812, "usb": 6}
    if correlated_df is None or correlated_df.empty:
        return {}
    counts = correlated_df["Source"].astype(str).value_counts()
    result = {}
    for source, number in counts.items():
        result[str(source)] = int(number)
    return result
