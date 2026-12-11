# evaluate_subset.py  --  HOW GOOD IS THE SAVED MODEL?  (numbers for your report)
#
#     python evaluate_subset.py
#
# Grades the saved model (models\isolation_forest.pkl) on ALL demo employees, using the day table
# (built once by train_iforest.py / experiment_models.py; no 18-million-event reload).
# The answer key is used ONLY to grade. The tool never sees it.
#
# Three ways to raise a flag on an employee-DAY:
#   A) rules High AND forest unusual      (the project design)
#   B) rules Medium+ AND forest unusual   (softer rules)
#   C) forest only
#
# What counts as a malicious day:
#   exact days of the official answer key   if  data\demo\malicious_events_ground_truth.csv exists
#   otherwise every day inside the attack window.
#
# Insider "caught" = at least K flagged malicious days.
# Normal employee "wrongly flagged" = at least K flagged days anywhere (a harsh test: his whole period).

import argparse
import sys
from pathlib import Path

import pandas as pd

import config
from src.population import load_or_build_day_table
from src.risk_ml import predict_isolation_forest

parser = argparse.ArgumentParser()
parser.add_argument("--batch-size", type=int, default=100)
args = parser.parse_args()

demo = Path(config.DEMO_DIR)
truth_path = demo / "insiders_ground_truth.csv"
if not truth_path.exists():
    sys.exit("No insiders_ground_truth.csv in data\\demo - run prefilter.py first.")
truth = pd.read_csv(truth_path, dtype=str)
truth["user"] = truth["user"].str.strip().str.upper()
truth["start"] = pd.to_datetime(truth.get("start"), errors="coerce").dt.normalize()
truth["end"] = pd.to_datetime(truth.get("end"), errors="coerce").dt.normalize()
truth = truth.drop_duplicates("user")

table = load_or_build_day_table(args.batch_size)
table["Username"] = table["Username"].astype(str)
table["Date"] = pd.to_datetime(table["Date"]).astype("datetime64[ns]")
days = predict_isolation_forest(table)                              # the SAVED model
days["is_insider"] = days["Username"].isin(set(truth["user"]))
days = days.merge(truth[["user", "scenario", "start", "end"]], left_on="Username", right_on="user", how="left")

mal_path = demo / "malicious_events_ground_truth.csv"
if mal_path.exists():
    mal = pd.read_csv(mal_path, dtype={"Username": str})
    # events done under ANOTHER employee's account (scenario 3: "logs in as his supervisor") belong to an
    # innocent account, so they are not counted as the insider's own malicious days
    if "own_account" in mal.columns:
        mal = mal[mal["own_account"].astype(bool)]
    else:
        mal = mal[mal["Username"].isin(set(truth["user"]))]
    mal["Date"] = pd.to_datetime(mal["Timestamp"]).dt.normalize().astype("datetime64[ns]")
    marks = mal[["Username", "Date"]].drop_duplicates().assign(positive=True)
    days = days.merge(marks, on=["Username", "Date"], how="left")
    days["positive"] = days["positive"].fillna(False).astype(bool)
    label_text = "exact malicious days of the official answer key"
else:
    days["positive"] = days["is_insider"] & (days["Date"] >= days["start"]) & (days["Date"] <= days["end"])
    label_text = "all days inside the insider's attack window (run check_dataset.py for exact days)"

days["A"] = days["ml_anomaly"] & days["rule_high"].fillna(False).astype(bool)
days["B"] = days["ml_anomaly"] & days["rule_med_plus"].fillna(False).astype(bool)
days["C"] = days["ml_anomaly"]

n_bad = days.loc[days["is_insider"], "Username"].nunique()
normal = days[~days["is_insider"]]
n_normal = normal["Username"].nunique()
pos = days[days["positive"]]
n_with_pos = pos["Username"].nunique()

names = {"A": "A) rules High + forest    ", "B": "B) rules Medium+ + forest", "C": "C) forest only           "}
lines = ["Labels: " + label_text,
         "Demo subset: " + str(n_bad) + " malicious + " + str(n_normal) + " normal employees | forest contamination = "
         + str(config.IF_CONTAMINATION),
         "", "DAY LEVEL  (share of days that get a flag)",
         format("", "26") + " | malicious days | normal employees' days"]
for k in "ABC":
    lines.append(names[k] + " | " + format(pos[k].mean() if len(pos) else 0, ">14.1%") + " | " + format(normal[k].mean(), ">22.1%"))

lines += ["", "EMPLOYEE LEVEL  (K = number of flagged days needed to flag an employee)",
          format("", "26") + " | " + " | ".join("K=" + str(k) + ": caught / wrongly flagged" for k in (1, 3, 5))]
for key in "ABC":
    cells = []
    for k in (1, 3, 5):
        caught = int((pos.groupby("Username")[key].sum() >= k).sum())
        wrong = int((normal.groupby("Username")[key].sum() >= k).sum())
        cells.append(format(str(caught) + "/" + str(n_with_pos) + "  " + str(wrong) + "/" + str(n_normal), ">22"))
    lines.append(names[key] + " | " + " | ".join(cells))

lines += ["", "BY SCENARIO  (insiders caught, K=1)", format("", "26") + " | " + " | ".join("scenario " + s for s in sorted(truth["scenario"].unique()))]
for key in "ABC":
    cells = []
    for s in sorted(truth["scenario"].unique()):
        in_s = pos[pos["scenario"] == s]
        total = in_s["Username"].nunique()
        caught = int((in_s.groupby("Username")[key].sum() >= 1).sum())
        cells.append(format(str(caught) + "/" + str(total), ">10"))
    lines.append(names[key] + " | " + " | ".join(cells))

lines += ["", "Notes",
          "- The forest was trained on this same population (no labels were used).",
          "- Malicious users are about " + format(n_bad / max(n_bad + n_normal, 1), ".0%")
          + " of this demo but only about 7% of the full CERT data, so real-life precision would be lower."]

Path(config.REPORTS_DIR).mkdir(exist_ok=True)
days.groupby("Username").agg(is_insider=("is_insider", "first"), days=("Date", "size"), malicious_days=("positive", "sum"),
                             flagged_A=("A", "sum"), flagged_B=("B", "sum"), flagged_C=("C", "sum")) \
    .reset_index().to_csv(Path(config.REPORTS_DIR) / "coverage_report.csv", index=False)
Path(config.REPORTS_DIR, "coverage_summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print("\nSaved: " + str(Path(config.REPORTS_DIR) / "coverage_report.csv") + " and coverage_summary.txt")
