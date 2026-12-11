# rank_employees.py  --  THE REVIEW QUEUE: rank ALL employees, then see where the 70 insiders land
#
#     python rank_employees.py
#
# Needs the saved model:  python train_iforest.py --features both   (done once, fast)
#
# How a tool like this "catches" threats in practice: it cannot know who is guilty, so it makes a
# REVIEW QUEUE. Every employee gets a suspicion score and the security analyst checks the queue
# from the top. The question for the project is:
#       "If the analyst reviews the top N employees, how many of the 70 insiders are inside?"
#
# Suspicion score of an employee = the average of his 5 strangest days (so one odd day does not
# decide, and a long busy period does not drown a short attack). The forest scored every day
# without seeing any labels. The answer key is used ONLY to grade the queue, at the very end.
#
# Output:  reports\review_queue.csv       all employees, ranked
#          reports\insider_rank_sheet.csv the 70 insiders: answer file, scenario, rank in the queue

import sys
from pathlib import Path

import pandas as pd

import config
from src.population import load_or_build_day_table
from src.risk_ml import predict_isolation_forest

demo = Path(config.DEMO_DIR)
truth_path = demo / "insiders_ground_truth.csv"
if not truth_path.exists():
    sys.exit("Missing " + str(truth_path))
truth = pd.read_csv(truth_path, dtype=str)
truth["user"] = truth["user"].str.strip().str.upper()
truth = truth.drop_duplicates("user")

table = load_or_build_day_table()
table["Username"] = table["Username"].astype(str)
days = predict_isolation_forest(table)                       # the saved model: no labels, no answer key
days["strict"] = days["ml_anomaly"] & days["rule_high"].fillna(False).astype(bool)

emp = days.groupby("Username").agg(
    days=("Date", "size"),
    unusual_days=("ml_anomaly", "sum"),
    strict_days=("strict", "sum"),
    top1=("ml_score", "max"),
    suspicion=("ml_score", lambda s: s.nlargest(5).mean()),
).reset_index()
emp["rank"] = emp["suspicion"].rank(ascending=False, method="first").astype(int)
emp["rank_by_top1"] = emp["top1"].rank(ascending=False, method="first").astype(int)
emp = emp.sort_values("rank").reset_index(drop=True)

# ---- the answer key is used from here on, only to grade ----
emp = emp.merge(truth[["user", "scenario"]], left_on="Username", right_on="user", how="left")
emp["is_insider"] = emp["user"].notna()
emp = emp.drop(columns="user")
n_total, n_ins = len(emp), int(emp["is_insider"].sum())

Path(config.REPORTS_DIR).mkdir(exist_ok=True)
emp.rename(columns={"is_insider": "insider_per_answer_key"}).to_csv(Path(config.REPORTS_DIR) / "review_queue.csv", index=False)

sheet = emp[emp["is_insider"]].copy()
sheet["answer_file"] = "r4.2-" + sheet["scenario"].astype(str) + "-" + sheet["Username"] + ".csv"
for n in (50, 100, 150):
    sheet["in_top_" + str(n)] = sheet["rank"] <= n
sheet = sheet[["rank", "Username", "scenario", "answer_file", "suspicion", "unusual_days", "strict_days",
               "in_top_50", "in_top_100", "in_top_150"]].sort_values("rank")
sheet.to_csv(Path(config.REPORTS_DIR) / "insider_rank_sheet.csv", index=False)

lines = []
lines.append(str(n_total) + " employees ranked, " + str(n_ins) + " of them are insiders per the answer key ("
             + format(n_ins / n_total, ".0%") + "). Chance would put " + format(n_ins / n_total, ".0%") + " insiders in any list.")
lines.append("")
lines.append("If the analyst reviews the top N employees of the queue:")
lines.append(format("N", ">6") + format("insiders found", ">16") + format("share of the 70", ">17") + format("by chance", ">12")
             + format("precision", ">11") + format("  (ranking by the single strangest day)", ""))
for n in (25, 50, 70, 100, 150, 200):
    found = int(((emp["rank"] <= n) & emp["is_insider"]).sum())
    alt = int(((emp["rank_by_top1"] <= n) & emp["is_insider"]).sum())
    lines.append(format(n, ">6") + format(found, ">16") + format(found / n_ins, ">17.0%") + format(round(n * n_ins / n_total, 1), ">12")
                 + format(found / n, ">11.0%") + "      " + str(alt) + " found")
lines.append("")
lines.append("By scenario, insiders inside the top 100:")
for s, g in sheet.groupby("scenario"):
    lines.append("  scenario " + str(s) + ": " + str(int((g["rank"] <= 100).sum())) + " of " + str(len(g)))
lines.append("")
lines.append("The 70 insiders, from highest rank to lowest (answer file = the official answer-key file):")
lines.append(format("rank", ">5") + "  " + format("user", "9") + format("scen", "5") + format("answer file", "26") + "queue")
for _, r in sheet.iterrows():
    tier = "top 50" if r["rank"] <= 50 else "top 100" if r["rank"] <= 100 else "top 150" if r["rank"] <= 150 else "beyond 150"
    lines.append(format(int(r["rank"]), ">5") + "  " + format(r["Username"], "9") + format(str(r["scenario"]), "5")
                 + format(r["answer_file"], "26") + tier)
lines.append("")
lines.append("Reading it: an insider inside the top N is 'caught' if the analyst has time to review N employees.")
lines.append("No insider is caught by reading the answer key - the queue was built before the key was opened.")

Path(config.REPORTS_DIR, "review_queue_summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print("\nSaved reports\\review_queue.csv, insider_rank_sheet.csv, review_queue_summary.txt")
