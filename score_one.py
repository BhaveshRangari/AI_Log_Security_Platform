# score_one.py  --  RUN THE RULES + ISOLATION FOREST ON ONE EMPLOYEE
#
#     python score_one.py                   (uses the first known insider)
#     python score_one.py --user AAF0535
#
# Needs the trained model (python train_iforest.py, already done once).
# Shows how many days the forest finds unusual and the 10 riskiest events.
# Saves every scored event to reports\scored_<USER>.csv (open in Excel).

import argparse
from pathlib import Path

import pandas as pd

import config
from src.correlate import filter_and_correlate
from src.ingest import load_demo_logs
from src.risk_ml import combine_scores, featurize_days, predict_isolation_forest, score_rules
from src.timeline import reconstruct_timeline

parser = argparse.ArgumentParser()
parser.add_argument("--user", help="employee ID, e.g. AAF0535")
args = parser.parse_args()

user = args.user
if not user:
    truth = Path(config.DEMO_DIR) / "insiders_ground_truth.csv"
    user = pd.read_csv(truth, dtype=str)["user"].iloc[0] if truth.exists() else None
if not user:
    raise SystemExit("Please give an employee:  python score_one.py --user AAF0535")
user = user.strip().upper()

print("Employee: " + user)
logs = load_demo_logs(users=[user])
timeline = reconstruct_timeline(filter_and_correlate(logs, user))        # Module 3
scored = score_rules(timeline)                                           # opinion 1: rules
daily = predict_isolation_forest(featurize_days(timeline))               # opinion 2: forest (saved model)
final = combine_scores(scored, daily)                                    # both together

print("Events: " + format(len(final), ",") + " | days: " + str(len(daily)))
print("Days the forest finds unusual: " + str(int(daily["ml_anomaly"].sum())) + " of " + str(len(daily)))
print("Events by confidence: " + str(final["Confidence"].value_counts().to_dict()))

rank = final["Confidence"].map({"High": 2, "Medium": 1, "Low": 0})
top = final.assign(_rank=rank).sort_values(["_rank", "Risk_Score", "ml_score"], ascending=False).head(10)
print("\nTop 10 riskiest events:")
for _, r in top.iterrows():
    print("  #" + str(r["Event_ID"]) + " " + str(r["Timestamp"]) + " " + format(r["Source"], "6") + " "
          + format(r["Confidence"], "6") + " score=" + str(r["Risk_Score"]) + " | "
          + str(r["Details"])[:60].encode("ascii", "replace").decode("ascii"))
    if r["Risk_Reasons"]:
        print("        why: " + r["Risk_Reasons"])

Path(config.REPORTS_DIR).mkdir(exist_ok=True)
out = Path(config.REPORTS_DIR) / ("scored_" + user + ".csv")
final.to_csv(out, index=False)
print("\nSaved all scored events: " + str(out))
