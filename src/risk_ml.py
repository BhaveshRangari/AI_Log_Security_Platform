# risk_ml.py  (Module 4)  --  RULES + ISOLATION FOREST
#
# Two separate "opinions" about every event:
#
# OPINION 1: RULES (a checklist written by us, fully explainable)
#   Every rule that fires adds points, for example "after hours +30", "USB +25".
#   Total = Risk_Score (0-100).   0-29 = Low,  30-59 = Medium,  60+ = High.
#   Good: we can always say exactly WHY.  Bad: only finds what we thought of.
#
# OPINION 2: ISOLATION FOREST (machine learning, unsupervised = no labels)
#   We describe every employee-DAY with 12 numbers (events, USB events, ...).
#   The forest asks: "is this day unusual compared with all the other days?"
#   Idea: draw random lines through the data. A strange point is separated from
#   the crowd after only a few cuts; a normal point needs many cuts. The forest
#   repeats this with 200 random trees and averages the result.
#   Good: can notice patterns we never wrote a rule for.
#   Bad: "unusual" does not always mean "malicious".
#
# COMBINING (Confidence)
#   signal 1 = the rules say High      signal 2 = the forest says the day is unusual
#   both signals -> High,  one -> Medium,  none -> Low
#
# The forest is TRAINED ONCE (train_iforest.py) and only LOADED afterwards.

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import config

# the 12 numbers that describe one employee-day
FEATURE_COLUMNS = [
    "n_events", "after_hours_events", "first_hour", "last_hour",
    "logon_count", "usb_events", "web_events", "file_events",
    "email_events", "external_emails", "suspicious_web", "distinct_pcs",
]

# "Personal" numbers: how far is THIS day from the employee's OWN usual day?
# (an employee who normally has 0 USB events and suddenly has 5 gets a big number,
#  even if 5 USB events would look ordinary for the company as a whole)
PERSONAL_SOURCE = [
    "n_events", "after_hours_events", "first_hour", "last_hour", "usb_events", "web_events",
    "file_events", "email_events", "external_emails", "suspicious_web", "distinct_pcs",
]
PERSONAL_COLUMNS = [c + "_vs_self" for c in PERSONAL_SOURCE]
ALL_FEATURE_COLUMNS = FEATURE_COLUMNS + PERSONAL_COLUMNS

LEVEL_NUMBER = {"Low": 0, "Medium": 1, "High": 2}


# ---------------------------------------------------------------------------
# small helpers used by both the rules and the ML features
# ---------------------------------------------------------------------------
def _to_minutes(hhmm):
    # "07:30" -> 450
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _after_hours_mask(timestamps, work_start, work_end):
    # True for events before work_start, or at/after work_end
    minutes = timestamps.dt.hour * 60 + timestamps.dt.minute
    return (minutes < _to_minutes(work_start)) | (minutes >= _to_minutes(work_end))


def _suspicious_web_mask(df):
    # True for web visits whose website name contains one of the suspicious keywords
    mask = pd.Series(False, index=df.index)
    keywords = config.SUSPICIOUS_WEB_KEYWORDS
    if not keywords:
        return mask
    is_web = df["Source"].astype(str) == "web"
    if is_web.any():
        pattern = "|".join(re.escape(k) for k in keywords)     # re.escape: "." means a real dot
        details = df.loc[is_web, "Details"].astype(str)
        mask.loc[is_web] = details.str.contains(pattern, case=False, regex=True)
    return mask


# ---------------------------------------------------------------------------
# OPINION 1: rule-based scoring
# ---------------------------------------------------------------------------
def score_rules(timeline_df, work_start=None, work_end=None, with_reasons=True):
    # Adds three columns: Risk_Score (0-100), Risk_Level (Low/Medium/High)
    # and Risk_Reasons (text list of the rules that fired).
    work_start = work_start or config.WORK_START
    work_end = work_end or config.WORK_END

    df = timeline_df.copy()
    source = df["Source"].astype(str)
    after = _after_hours_mask(df["Timestamp"], work_start, work_end)
    is_usb = source == "usb"

    # each rule = (which events, points, text shown to the investigator)
    rules = [
        (after, config.POINTS_AFTER_HOURS,
         "after-hours activity (outside " + work_start + "-" + work_end + ")"),
        (is_usb, config.POINTS_USB, "USB device event"),
        (is_usb & after, config.POINTS_USB_AFTER_HOURS, "USB device used after hours"),
    ]
    if config.ENABLE_EXTRA_RULES:
        external = df["External"].fillna(False).astype(bool) & (source == "email")
        rules.append((_suspicious_web_mask(df), config.POINTS_SUSPICIOUS_WEB, "visit to a suspicious website"))
        rules.append((external, config.POINTS_EXTERNAL_EMAIL, "email sent outside the company"))

    score = np.zeros(len(df), dtype=int)
    reasons = pd.Series("", index=df.index)
    for mask, points, text in rules:
        fired = mask.to_numpy()
        score = score + np.where(fired, points, 0)
        if with_reasons:
            piece = pd.Series(np.where(fired, text + " (+" + str(points) + "); ", ""), index=df.index)
            reasons = reasons + piece

    score = np.minimum(score, 100)
    df["Risk_Score"] = score
    df["Risk_Level"] = pd.cut(score, bins=[-1, config.MEDIUM_FROM - 1, config.HIGH_FROM - 1, 100],
                              labels=["Low", "Medium", "High"]).astype(str)
    if with_reasons:
        df["Risk_Reasons"] = reasons.str.rstrip("; ")
    return df


# ---------------------------------------------------------------------------
# personal baseline: compare each day with the SAME employee's usual days
# ---------------------------------------------------------------------------
def add_personal_deviation(days_df, min_days=10):
    # For every employee we find the MEDIAN of each number (his usual day) and the
    # MAD (how much his days normally vary). Then:   (today - usual) / normal variation.
    # 0 = a usual day for him, big = very different from his own normal.
    # The variation is never smaller than 1, so a quiet employee with 0 USB events
    # and one with 3 USB events today gets "+3". Employees with fewer than min_days
    # days have no reliable baseline, so they get 0.
    out = days_df.copy()
    if len(out) == 0:
        for col in PERSONAL_COLUMNS:
            out[col] = pd.Series(dtype=float)
        return out

    by_user = out.groupby("Username", observed=True)
    enough = (by_user["Date"].transform("size") >= min_days).to_numpy()
    for col in PERSONAL_SOURCE:
        usual = by_user[col].transform("median")
        spread = (out[col] - usual).abs().groupby(out["Username"], observed=True).transform("median")
        scale = np.maximum(1.4826 * spread, 1.0)
        out[col + "_vs_self"] = np.where(enough, (out[col] - usual) / scale, 0.0)
    return out


# ---------------------------------------------------------------------------
# events -> one row of numbers per employee-day  (input of the forest)
# ---------------------------------------------------------------------------
def featurize_days(timeline_df, work_start=None, work_end=None):
    # Works for ONE employee's timeline or for the whole population.
    work_start = work_start or config.WORK_START
    work_end = work_end or config.WORK_END

    source = timeline_df["Source"].astype(str)
    event_type = timeline_df["Event_Type"].astype(str)
    ts = timeline_df["Timestamp"]

    d = pd.DataFrame({
        "Username": timeline_df["Username"].astype(str),
        "Date": ts.dt.normalize(),
        "hour": ts.dt.hour + ts.dt.minute / 60.0,
        "after": _after_hours_mask(ts, work_start, work_end),
        "logon": (source == "login") & (event_type == "Logon"),
        "usb": source == "usb",
        "web": source == "web",
        "file": source == "file",
        "email": source == "email",
        "ext": timeline_df["External"].fillna(False).astype(bool) & (source == "email"),
        "susp": _suspicious_web_mask(timeline_df),
        "pc": timeline_df["PC"].astype(str),
    })

    days = d.groupby(["Username", "Date"], observed=True).agg(
        n_events=("hour", "size"),
        after_hours_events=("after", "sum"),
        first_hour=("hour", "min"),
        last_hour=("hour", "max"),
        logon_count=("logon", "sum"),
        usb_events=("usb", "sum"),
        web_events=("web", "sum"),
        file_events=("file", "sum"),
        email_events=("email", "sum"),
        external_emails=("ext", "sum"),
        suspicious_web=("susp", "sum"),
        distinct_pcs=("pc", "nunique"),
    ).reset_index()
    return add_personal_deviation(days)


# ---------------------------------------------------------------------------
# OPINION 2: Isolation Forest  (train once, load and predict later)
# ---------------------------------------------------------------------------
def train_isolation_forest_offline(daily_df, contamination=None, save_path=None, features=None):
    # Learns what a normal employee-day looks like and saves the model to disk.
    # No insider/not-insider labels are used.
    # features = which numbers the forest may look at (default: the 12 company-wide numbers;
    #            ALL_FEATURE_COLUMNS also adds the 11 "compared with himself" numbers).
    if daily_df is None or len(daily_df) == 0:
        raise ValueError("There are no employee-days to train on.")
    features = list(features or FEATURE_COLUMNS)
    missing = [c for c in features if c not in daily_df.columns]
    if missing:
        raise ValueError("Training table is missing feature column(s): " + str(missing))

    contamination = contamination or config.IF_CONTAMINATION
    save_path = Path(save_path or config.IFOREST_PATH)

    model = IsolationForest(n_estimators=config.IF_N_ESTIMATORS, contamination=contamination,
                            random_state=config.RANDOM_SEED, n_jobs=-1)
    model.fit(daily_df[features])

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features}, save_path)


def predict_isolation_forest(daily_df, model_path=None):
    # Loads the saved forest and adds two columns:
    #   ml_anomaly (True/False)   ml_score (bigger = stranger)
    model_path = Path(model_path or config.IFOREST_PATH)
    if not model_path.exists():
        raise FileNotFoundError("Trained model not found at " + str(model_path)
                                + ". Run  python train_iforest.py  once, then try again.")

    bundle = joblib.load(model_path)
    missing = [c for c in bundle["features"] if c not in daily_df.columns]
    if missing:
        raise ValueError("The day table is missing feature column(s) the model needs: " + str(missing))
    X = daily_df[bundle["features"]]
    out = daily_df.copy()
    out["ml_anomaly"] = bundle["model"].predict(X) == -1            # scikit-learn: -1 means outlier
    out["ml_score"] = (-bundle["model"].score_samples(X)).round(4)   # flipped so bigger = stranger
    return out


# ---------------------------------------------------------------------------
# COMBINING the two opinions
# ---------------------------------------------------------------------------
def combine_scores(scored_df, daily_ml_df, rule_level="High"):
    # Copies each day's ml_anomaly / ml_score onto every event of that day and
    # adds Confidence (High / Medium / Low).
    # rule_level = how strong the rules must be to count as signal 1:
    #   "High" (default, the project design) or "Medium" (a softer setting for experiments).
    if rule_level not in ("High", "Medium"):
        raise ValueError("rule_level must be 'High' or 'Medium'.")

    df = scored_df.copy()
    key = pd.DataFrame({"Username": df["Username"].astype(str),
                        "Date": df["Timestamp"].dt.normalize()})
    ml = daily_ml_df[["Username", "Date", "ml_anomaly", "ml_score"]].copy()
    ml["Username"] = ml["Username"].astype(str)

    merged = key.merge(ml, on=["Username", "Date"], how="left")      # keeps the same row order
    df["ml_anomaly"] = (merged["ml_anomaly"] == True).to_numpy()      # a day with no forest result counts as False
    df["ml_score"] = merged["ml_score"].fillna(0.0).to_numpy()

    level_number = df["Risk_Level"].map(LEVEL_NUMBER)
    rules_signal = (level_number >= LEVEL_NUMBER[rule_level]).astype(int)
    signals = rules_signal + df["ml_anomaly"].astype(int)
    df["Confidence"] = np.select([signals >= 2, signals == 1], ["High", "Medium"], default="Low")
    return df
