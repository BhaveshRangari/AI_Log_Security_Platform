# experiment_models.py  --  DOES "COMPARE WITH HIS OWN NORMAL" HELP?  (a fair experiment)
#
#     python experiment_models.py
#
# Trains three Isolation Forests on the SAME employee-days and compares them:
#   V0  the 12 company-wide numbers (what we have now)
#   V1  those 12 + 11 numbers "compared with the employee's own usual day"
#   V2  only the 11 "compared with his own usual day" numbers
# The forests never see labels. The answer key is used only to GRADE them.
#
# To keep the experiment honest the employees are split in two halves (fixed seed):
#   DEV  half = use it to CHOOSE the best version
#   TEST half = quote THESE numbers in your report (the chosen version has never been tuned on them)
#
# The first run builds the "day table" from the 18 million events (slow, done once, then saved).
# What counts as a malicious day:
#   * if data\demo\malicious_events_ground_truth.csv exists (python check_dataset.py):
#       the days with at least one malicious event of the official answer key   (exact)
#   * otherwise: every day inside the insider's attack window                   (rough)

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

import config
from src.population import load_or_build_day_table
from src.risk_ml import ALL_FEATURE_COLUMNS, FEATURE_COLUMNS, PERSONAL_COLUMNS

parser = argparse.ArgumentParser()
parser.add_argument("--batch-size", type=int, default=100, help="employees loaded at a time (first run only)")
parser.add_argument("--rebuild", action="store_true", help="rebuild the day table")
args = parser.parse_args()

demo = Path(config.DEMO_DIR)
truth_path = demo / "insiders_ground_truth.csv"
if not truth_path.exists():
    sys.exit("Missing " + str(truth_path))
truth = pd.read_csv(truth_path, dtype=str)
truth["user"] = truth["user"].str.strip().str.upper()
truth = truth.drop_duplicates("user")
truth["start"] = pd.to_datetime(truth.get("start"), errors="coerce").dt.normalize()
truth["end"] = pd.to_datetime(truth.get("end"), errors="coerce").dt.normalize()

table = load_or_build_day_table(args.batch_size, args.rebuild)
table["Username"] = table["Username"].astype(str)
table["Date"] = pd.to_datetime(table["Date"]).astype("datetime64[ns]")
table["is_insider"] = table["Username"].isin(set(truth["user"]))

# ---- which days are "malicious"? ----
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
    days = mal[["Username", "Date"]].drop_duplicates().assign(positive=True)
    table = table.merge(days, on=["Username", "Date"], how="left")
    table["positive"] = table["positive"].fillna(False).astype(bool)
    label_text = "exact malicious days from the official answer key"
else:
    table = table.merge(truth[["user", "start", "end"]], left_on="Username", right_on="user", how="left")
    table["positive"] = table["is_insider"] & (table["Date"] >= table["start"]) & (table["Date"] <= table["end"])
    label_text = "all days inside the insider's attack window (run check_dataset.py for exact days)"
n_pos = int(table["positive"].sum())

# ---- split the employees into DEV and TEST halves ----
rng = np.random.RandomState(config.RANDOM_SEED)


def halves(names):
    names = sorted(names)
    order = rng.permutation(len(names))
    dev = {names[i] for i in order[:len(names) // 2]}
    return dev, set(names) - dev


dev_i, test_i = halves(set(truth["user"]) & set(table["Username"]))
dev_n, test_n = halves(set(table["Username"]) - set(truth["user"]))
groups = {"DEV": dev_i | dev_n, "TEST": test_i | test_n}

print("\nLabels: " + label_text)
print(format(len(table), ",") + " employee-days | " + format(n_pos, ",") + " malicious days | "
      + str(table["Username"].nunique()) + " employees")
print("DEV half: " + str(len(dev_i)) + " insiders + " + str(len(dev_n)) + " normal | TEST half: "
      + str(len(test_i)) + " insiders + " + str(len(test_n)) + " normal")

variants = {
    "V0 company-wide (12)": FEATURE_COLUMNS,
    "V1 company + own-normal (23)": ALL_FEATURE_COLUMNS,
    "V2 own-normal only (11)": PERSONAL_COLUMNS,
}


def grade(df, score, anomaly):
    # df = the employee-days of one group;  score / anomaly = the forest's result for those days
    d = df.assign(score=score, anomaly=anomaly)
    keep = d["positive"] | ~d["is_insider"]                 # malicious days + normal employees' days
    e = d[keep]
    out = {}
    out["day_auc"] = roc_auc_score(e["positive"], e["score"]) if e["positive"].any() and (~e["positive"]).any() else np.nan

    per_emp = d.groupby("Username").agg(top=("score", "max"), ins=("is_insider", "first")).sort_values("top", ascending=False)
    out["emp_auc"] = roc_auc_score(per_emp["ins"], per_emp["top"]) if per_emp["ins"].nunique() == 2 else np.nan
    n_ins = int(per_emp["ins"].sum())
    out["r_prec"] = per_emp["ins"].head(n_ins).mean() if n_ins else np.nan

    for name, flag in (("C", d["anomaly"]), ("A", d["anomaly"] & d["rule_high"].fillna(False).astype(bool))):
        f = flag[keep]
        tp, fp, fn = int((f & e["positive"]).sum()), int((f & ~e["positive"]).sum()), int((~f & e["positive"]).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[name + "_p"], out[name + "_r"] = p, r
        out[name + "_f1"] = 2 * p * r / (p + r) if p + r else 0.0
        ins_with_pos = d[d["positive"]].groupby("Username").size().index
        caught = d[d["positive"] & flag].groupby("Username").size().index
        out[name + "_caught"] = str(len(caught)) + "/" + str(len(ins_with_pos))
        normals = d[~d["is_insider"]]
        wrong = normals[flag[normals.index]].groupby("Username").size().index
        out[name + "_wrong"] = str(len(wrong)) + "/" + str(normals["Username"].nunique())
    return out


rows = []
for vname, feats in variants.items():
    print("Training " + vname + " ...")
    model = IsolationForest(n_estimators=config.IF_N_ESTIMATORS, contamination=config.IF_CONTAMINATION,
                            random_state=config.RANDOM_SEED, n_jobs=-1)
    model.fit(table[feats])                                   # NO labels
    score = -model.score_samples(table[feats])
    anomaly = model.predict(table[feats]) == -1
    for gname, members in groups.items():
        sel = table["Username"].isin(members).to_numpy()
        res = grade(table[sel].reset_index(drop=True), score[sel], anomaly[sel])
        res.update({"variant": vname, "group": gname})
        rows.append(res)
res = pd.DataFrame(rows)

lines = []
for gname in ("DEV", "TEST"):
    g = res[res["group"] == gname]
    lines.append("")
    lines.append("=" * 100)
    lines.append(gname + " HALF" + ("   (use this to choose)" if gname == "DEV" else "   (quote this in your report)"))
    lines.append("=" * 100)
    lines.append("Ranking quality, no threshold (higher is better; 0.5 = guessing, 1.0 = perfect)")
    lines.append(format("", "30") + format("day AUC", ">9") + format("employee AUC", ">14") + format("R-precision", ">13"))
    for _, r in g.iterrows():
        lines.append(format(r["variant"], "30") + format(r["day_auc"], ">9.3f") + format(r["emp_auc"], ">14.3f") + format(r["r_prec"], ">13.2f"))
    lines.append("At the normal 5% flag, malicious days vs. normal employees' days")
    lines.append(format("", "30") + "  forest only: precision recall   F1   caught  wrongly | project design (rules High + forest): precision recall   F1   caught  wrongly")
    for _, r in g.iterrows():
        lines.append(format(r["variant"], "30") + format("", "14") + format(r["C_p"], ">9.3f") + format(r["C_r"], ">7.3f") + format(r["C_f1"], ">7.3f")
                     + format(r["C_caught"], ">8") + format(r["C_wrong"], ">9") + "   |" + format("", "26")
                     + format(r["A_p"], ">9.3f") + format(r["A_r"], ">7.3f") + format(r["A_f1"], ">7.3f")
                     + format(r["A_caught"], ">8") + format(r["A_wrong"], ">9"))

dev = res[res["group"] == "DEV"].set_index("variant")
best = dev["day_auc"].idxmax()
lines.append("")
lines.append("Best version on the DEV half (highest day AUC): " + best)
lines.append("-> quote that version's TEST numbers. R-precision = of the N top-ranked employees, how many are insiders")
lines.append("   (N = number of insiders in the half); guessing would give about " + format(len(dev_i) / max(len(dev_i) + len(dev_n), 1), ".0%") + ".")
lines.append("Caution: this demo has far more insiders (about 12% of employees) than the full dataset (about 7%),")
lines.append("so precision here looks better than it would in real life.")

Path(config.REPORTS_DIR).mkdir(exist_ok=True)
Path(config.REPORTS_DIR, "experiment_results.txt").write_text("Labels: " + label_text + "\n" + "\n".join(lines), encoding="utf-8")
res.to_csv(Path(config.REPORTS_DIR) / "experiment_results.csv", index=False)
print("\n".join(lines))
print("\nSaved reports\\experiment_results.txt and experiment_results.csv")
print("Next:  python train_iforest.py --features <base|both|personal>   for the version you choose.")
