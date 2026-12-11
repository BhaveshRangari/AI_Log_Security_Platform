# match_insiders.py  --  THE 70-INSIDER MATCH SHEET (to show your faculty)
#
#     python match_insiders.py
#
# Run  python check_dataset.py  first (it creates data\demo\malicious_events_ground_truth.csv).
#
# For EACH of the 70 known insiders it shows, side by side:
#   * who he is and which scenario he belongs to          (official answer key)
#   * how many malicious events the answer key lists      (official answer key)
#   * how many of them we found in our demo logs          (our data)
#   * on how many of his truly malicious DAYS our tool raised a flag   (our tool)
# and then a simple verdict: CAUGHT or MISSED.
#
# The answer key is used ONLY to grade the tool. The tool never sees it.
#
# Output: a table on screen + reports\insider_match_sheet.csv (open it in Excel).

import sys
from pathlib import Path

import pandas as pd

import config
from src.ingest import load_demo_logs
from src.risk_ml import combine_scores, featurize_days, predict_isolation_forest, score_rules

demo = Path(config.DEMO_DIR)
truth_path = demo / "insiders_ground_truth.csv"
mal_path = demo / "malicious_events_ground_truth.csv"
if not truth_path.exists():
    sys.exit("Missing " + str(truth_path) + " (made by prefilter.py).")
if not mal_path.exists():
    sys.exit("Missing " + str(mal_path) + ".  Run  python check_dataset.py  first.")

truth = pd.read_csv(truth_path, dtype=str)
truth["user"] = truth["user"].str.strip().str.upper()
truth = truth.drop_duplicates("user")
truth["start"] = pd.to_datetime(truth.get("start"), errors="coerce")
truth["end"] = pd.to_datetime(truth.get("end"), errors="coerce")

mal = pd.read_csv(mal_path, dtype={"Username": str, "scenario": str})
if "owner" not in mal.columns:
    mal["owner"] = mal["Username"]
    mal["own_account"] = True
mal["own_account"] = mal["own_account"].astype(bool)
mal["Timestamp"] = pd.to_datetime(mal["Timestamp"])
mal["Date"] = mal["Timestamp"].dt.normalize()
mal["in_demo"] = mal["in_demo"].astype(bool)

insiders = sorted(truth["user"])
print("Scoring the " + str(len(insiders)) + " insiders with the saved model (reads the demo logs; a few minutes)...")
logs = load_demo_logs(users=insiders)
parts = [t for t in logs.values() if t is not None and len(t) > 0]
events = pd.concat(parts, ignore_index=True)
events["Username"] = events["Username"].astype(str)

scored = score_rules(events, with_reasons=False)
daily = predict_isolation_forest(featurize_days(events))
final = combine_scores(scored, daily)

# one row per employee-day: was ANY event flagged?
final["Date"] = final["Timestamp"].dt.normalize()
day_flags = final.groupby(["Username", "Date"]).agg(
    flag_strict=("Confidence", lambda s: (s == "High").any()),      # rules High AND forest unusual
    flag_forest=("ml_anomaly", "any"),                              # forest unusual only
).reset_index()

mal_days = mal[mal["own_account"]].drop_duplicates(["Username", "Date"]).merge(day_flags, on=["Username", "Date"], how="left")
mal_days[["flag_strict", "flag_forest"]] = mal_days[["flag_strict", "flag_forest"]].fillna(False).astype(bool)

rows = []
for _, t in truth.iterrows():
    u = t["user"]
    m = mal[mal["owner"] == u]                      # every event of his answer file
    d = mal_days[mal_days["Username"] == u]
    n_days = len(d)
    hit_strict, hit_forest = int(d["flag_strict"].sum()), int(d["flag_forest"].sum())
    rows.append({
        "user": u, "scenario": t["scenario"],
        "window_start": t["start"].date() if pd.notna(t["start"]) else "",
        "window_end": t["end"].date() if pd.notna(t["end"]) else "",
        "malicious_events": len(m), "found_in_our_logs": int(m["in_demo"].sum()),
        "malicious_days": n_days,
        "days_flagged_strict": hit_strict, "days_flagged_forest_only": hit_forest,
        "verdict_strict": "CAUGHT" if hit_strict >= 1 else "MISSED",
        "verdict_forest_only": "CAUGHT" if hit_forest >= 1 else "MISSED",
    })
sheet = pd.DataFrame(rows).sort_values(["scenario", "user"]).reset_index(drop=True)

Path(config.REPORTS_DIR).mkdir(exist_ok=True)
out = Path(config.REPORTS_DIR) / "insider_match_sheet.csv"
sheet.to_csv(out, index=False)

# ---------------- what to show ----------------
total = len(sheet)
print("\n" + "=" * 78)
print("MATCH SHEET SUMMARY")
print("=" * 78)
print("Insiders in the official answer key         : " + str(total))
print("Malicious events in the answer key          : " + format(int(sheet['malicious_events'].sum()), ","))
print("... found in our demo logs                  : " + format(int(sheet['found_in_our_logs'].sum()), ","))
print("Malicious employee-days                     : " + format(int(sheet['malicious_days'].sum()), ","))
print("")
print("Insider CAUGHT = the tool flagged at least one of his truly malicious days.")
print("  strict    (rules High + forest unusual) : " + str((sheet['verdict_strict'] == 'CAUGHT').sum()) + " of " + str(total))
print("  forest only                             : " + str((sheet['verdict_forest_only'] == 'CAUGHT').sum()) + " of " + str(total))
print("")
print("By scenario (strict):")
print(format("scenario", "10") + format("insiders", ">9") + format("caught", ">8") + format("missed", ">8"))
for sc, g in sheet.groupby("scenario"):
    caught = int((g["verdict_strict"] == "CAUGHT").sum())
    print(format(str(sc), "10") + format(len(g), ">9") + format(caught, ">8") + format(len(g) - caught, ">8"))

print("\nMissed insiders (strict):")
missed = sheet[sheet["verdict_strict"] == "MISSED"]
print("  " + (", ".join(missed["user"] + " (s" + missed["scenario"].astype(str) + ")") if len(missed) else "none"))
print("\nSaved the full 70-row sheet: " + str(out) + "  (open it in Excel)")
print("Note: 'caught' is a generous test (one flagged day is enough). The tool also flags some")
print("normal employees; see evaluate_subset.py for that side.")
