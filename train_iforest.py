# train_iforest.py  --  TRAIN THE ISOLATION FOREST (run once, or again after changes)
#
#     python train_iforest.py                       (the 12 company-wide numbers, as before)
#     python train_iforest.py --features both       (12 company-wide + 11 "compared with his own normal")
#     python train_iforest.py --features personal   (only the 11 "own normal" numbers)
#
# Choose the version with  python experiment_models.py  (look at the DEV half).
# Training uses the "day table" (one row per employee-day). The first time it is built from the
# 18 million events (slow, a few batches at a time); after that it is loaded in seconds.
# No insider labels are used. The result is saved to models\isolation_forest.pkl, and the app only
# LOADS it. The saved file remembers which numbers it uses, so nothing else needs to change.
#
# Other options:  --batch-size 50   (if the computer runs out of memory while building the table)
#                 --rebuild         (force a fresh day table)

import argparse

import config
from src.population import load_or_build_day_table
from src.risk_ml import ALL_FEATURE_COLUMNS, FEATURE_COLUMNS, PERSONAL_COLUMNS, train_isolation_forest_offline

parser = argparse.ArgumentParser()
parser.add_argument("--features", choices=["base", "both", "personal"], default="base")
parser.add_argument("--batch-size", type=int, default=100, help="employees loaded at a time")
parser.add_argument("--rebuild", action="store_true", help="rebuild the day table from the logs")
args = parser.parse_args()

feature_lists = {"base": FEATURE_COLUMNS, "both": ALL_FEATURE_COLUMNS, "personal": PERSONAL_COLUMNS}
features = feature_lists[args.features]

days = load_or_build_day_table(args.batch_size, args.rebuild)
print(format(len(days), ",") + " employee-days from " + str(days["Username"].nunique()) + " employees")
print("Training on the '" + args.features + "' numbers (" + str(len(features)) + " features)...")

train_isolation_forest_offline(days, features=features)
print("Saved model -> " + str(config.IFOREST_PATH))
