# check_sites.py  --  ARE OUR "SUSPICIOUS WEBSITE" KEYWORDS ANY GOOD?
#
#     python check_sites.py
#
# The keywords in config.py (wikileaks, monster.com, ...) were educated guesses.
# This script checks them against your REAL demo web log (data\demo\http.csv):
#
#   PART 1  for every keyword: does it match anything? how many normal employees
#           match it (too many = noisy)? did insiders visit it during their attack window?
#   PART 2  websites that insiders visited in their attack window but almost no
#           normal employee visits = candidates for NEW keywords.
#
# The known insiders are used ONLY to sanity-check the keywords. Do not keep adding
# words until the score looks perfect - that would be tuning on the answers.

import re
import sys
from pathlib import Path

import pandas as pd

import config

demo = Path(config.DEMO_DIR)
web_file = demo / config.LOG_FILES["web"]
truth_path = demo / "insiders_ground_truth.csv"
cm = config.COLUMN_MAPS["web"]
DATE, USER, URL = cm["timestamp"], cm["username"], cm["url"]

if not web_file.exists():
    sys.exit("Cannot find " + str(web_file))
if not truth_path.exists():
    sys.exit("Cannot find " + str(truth_path) + " (needed to know who the insiders are).")

truth = pd.read_csv(truth_path, dtype=str)
truth["user"] = truth["user"].str.strip().str.upper()
truth["start"] = pd.to_datetime(truth.get("start"), errors="coerce").dt.normalize()
truth["end"] = pd.to_datetime(truth.get("end"), errors="coerce").dt.normalize()
truth = truth.drop_duplicates("user")[["user", "start", "end"]]
insiders = set(truth["user"])

print("Reading " + str(web_file) + " in pieces (may take a few minutes)...")
pieces = []
total_rows = 0
for chunk in pd.read_csv(web_file, usecols=[DATE, USER, URL], dtype=str, chunksize=500_000):
    total_rows += len(chunk)
    chunk["user"] = chunk[USER].astype(str).str.strip().str.split("/").str[-1].str.upper()
    chunk["site"] = chunk[URL].astype(str).str.strip().str.lower()
    chunk["when"] = pd.to_datetime(chunk[DATE], format=config.TIMESTAMP_FORMAT, errors="coerce")
    chunk = chunk.merge(truth, on="user", how="left")
    chunk["in_window"] = (chunk["when"] >= chunk["start"]) & (chunk["when"] < chunk["end"] + pd.Timedelta(days=1))
    # shrink: one row per (site, user, in_window) with a visit count
    pieces.append(chunk.groupby(["site", "user", "in_window"]).size().rename("visits").reset_index())

table = pd.concat(pieces).groupby(["site", "user", "in_window"], as_index=False)["visits"].sum()
table["is_insider"] = table["user"].isin(insiders)
users_all = set(table["user"])
n_normal = len(users_all - insiders)
n_insiders = len(users_all & insiders)
print("  " + format(total_rows, ",") + " web visits, " + format(table["site"].nunique(), ",") + " different websites, "
      + str(n_insiders) + " insiders + " + str(n_normal) + " normal employees\n")


def safe(text):
    return str(text).encode("ascii", "replace").decode("ascii")


# ---------------- PART 1: our keywords ----------------
print("=" * 100)
print("PART 1  Our keywords from config.py")
print("=" * 100)
rows = []
for kw in config.SUSPICIOUS_WEB_KEYWORDS:
    k = kw.strip().lower()
    hit = table[table["site"].str.contains(re.escape(k), regex=True)]
    normal_users = hit.loc[~hit["is_insider"], "user"].nunique()
    insider_users = hit.loc[hit["is_insider"], "user"].nunique()
    window_users = hit.loc[hit["in_window"], "user"].nunique()
    visits = int(hit["visits"].sum())

    if "/" in k:
        verdict = "CAN NEVER MATCH (the prefilter keeps only the website name, no path) - remove or shorten"
    elif visits == 0:
        verdict = "never appears in the data - useless here"
    elif normal_users > 0.2 * max(n_normal, 1):
        verdict = "TOO COMMON among normal employees - will cause false alarms"
    elif window_users > 0:
        verdict = "GOOD - insiders visit it during their attack window"
    elif insider_users > 0:
        verdict = "seen by insiders, but not inside an attack window"
    else:
        verdict = "matches only normal employees - weak"
    rows.append({"keyword": k, "visits": visits, "normal_users": normal_users, "insiders_ever": insider_users,
                 "insiders_in_window": window_users, "verdict": verdict})
    print(format(k, "18") + " visits=" + format(visits, ">7,") + "  normal users=" + format(normal_users, ">3") + "/" + str(n_normal)
          + "  insiders in window=" + format(window_users, ">2") + "/" + str(n_insiders) + "   " + verdict)

# ---------------- PART 2: candidate new keywords ----------------
print("\n" + "=" * 100)
print("PART 2  Websites insiders visited in their attack window that few normal employees visit")
print("=" * 100)
in_win = table[table["in_window"]]
per_site = pd.DataFrame({
    "insiders_in_window": in_win.groupby("site")["user"].nunique(),
    "window_visits": in_win.groupby("site")["visits"].sum(),
    "normal_users": table[~table["is_insider"]].groupby("site")["user"].nunique(),
    "all_visits": table.groupby("site")["visits"].sum(),
}).fillna(0).astype(int).reset_index()

max_normal = max(2, int(0.02 * n_normal))
cand = per_site[(per_site["insiders_in_window"] >= 2) & (per_site["normal_users"] <= max_normal)]
cand = cand.sort_values(["insiders_in_window", "window_visits"], ascending=False).head(30)
keywords_lower = [k.strip().lower() for k in config.SUSPICIOUS_WEB_KEYWORDS]
cand["already_covered"] = cand["site"].apply(lambda s: any(k in s for k in keywords_lower))

if cand.empty:
    print("None found (needs >= 2 insiders in a window and <= " + str(max_normal) + " normal employees).")
else:
    print("(visited by >= 2 insiders inside their window, and by <= " + str(max_normal) + " normal employees)")
    for _, r in cand.iterrows():
        print("  " + format(safe(r["site"]), "40") + " insiders=" + format(int(r["insiders_in_window"]), ">2")
              + "  window visits=" + format(int(r["window_visits"]), ">5") + "  normal users=" + str(int(r["normal_users"]))
              + ("   [already covered]" if r["already_covered"] else "   <-- not in your keyword list"))

Path(config.REPORTS_DIR).mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(Path(config.REPORTS_DIR) / "sites_keyword_check.csv", index=False)
cand.to_csv(Path(config.REPORTS_DIR) / "sites_candidates.csv", index=False)
print("\nSaved reports\\sites_keyword_check.csv and reports\\sites_candidates.csv")
print("Reminder: use this to remove useless/noisy keywords and add clearly relevant ones;")
print("do not keep adding words until the score looks perfect.")
