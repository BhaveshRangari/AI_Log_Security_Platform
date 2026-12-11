"""
config.py  --  ONE place for every setting in the project.

Why this file exists
--------------------
Instead of scattering "magic values" (folder paths, working hours, point
values, column names) across many files, we keep them all here. If your
faculty says "change working hours to 8-17", you edit ONE line below and
the whole project follows.

You normally only need to edit the lines marked  <-- EDIT ME.
"""

from pathlib import Path

# python-dotenv lets us read secrets (your API key) from a file called .env
# so the key is never written inside the code. If it isn't installed we just skip.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# --------------------------------------------------------------------------
# 1. FOLDERS
# --------------------------------------------------------------------------
# BASE_DIR = the folder this file lives in (the project root).
BASE_DIR = Path(__file__).resolve().parent

# Where your ORIGINAL CERT r4.2 files live (folder inside a folder).   <-- EDIT ME if different
RAW_DIR = BASE_DIR / "r4.2" / "r4.2"

# Where the small demo subset (output of prefilter.py) is written / read.
DEMO_DIR = BASE_DIR / "data" / "demo"

MODELS_DIR = BASE_DIR / "models"      # saved Isolation Forest lives here
REPORTS_DIR = BASE_DIR / "reports"    # coverage report from evaluate_subset.py
IFOREST_PATH = MODELS_DIR / "isolation_forest.pkl"

# --------------------------------------------------------------------------
# 2. THE 5 LOG FILES AND THEIR COLUMN NAMES
# --------------------------------------------------------------------------
# log_type -> file name
LOG_FILES = {
    "login": "logon.csv",
    "usb":   "device.csv",
    "web":   "http.csv",
    "file":  "file.csv",
    "email": "email.csv",
}

# For each log type: our "standard role" -> the column name in the raw CSV.
# If your device.csv header turns out different, fix it HERE only.
# (We deliberately leave out the huge 'content' columns - not needed.)
COLUMN_MAPS = {
    "login": {"timestamp": "date", "username": "user", "pc": "pc", "activity": "activity"},
    "usb":   {"timestamp": "date", "username": "user", "pc": "pc", "activity": "activity"},
    "web":   {"timestamp": "date", "username": "user", "pc": "pc", "url": "url"},
    "file":  {"timestamp": "date", "username": "user", "pc": "pc", "filename": "filename"},
    "email": {"timestamp": "date", "username": "user", "pc": "pc", "to": "to", "cc": "cc",
              "bcc": "bcc", "from": "from", "size": "size", "attachments": "attachments"},
}

# CERT timestamps look like 01/04/2010 07:12:45  (month/day/year)
TIMESTAMP_FORMAT = "%m/%d/%Y %H:%M:%S"

# Rows read at a time from big files (keeps memory low).
CHUNKSIZE = 500_000

# --------------------------------------------------------------------------
# 3. PROTOTYPE DEMO SUBSET (used by prefilter.py)
# --------------------------------------------------------------------------
N_NORMAL_USERS = 500   # random normal employees added next to the insiders
RANDOM_SEED = 42          # same seed = same random employees every time
DATASET_VERSION = "4.2"   # used to pick the right rows out of insiders.csv

# --------------------------------------------------------------------------
# 4. RISK RULES (the "explainable" half of the scoring)
# --------------------------------------------------------------------------
WORK_START = "07:00"      # <-- EDIT ME  (24-hour clock)
WORK_END = "18:00"

POINTS_AFTER_HOURS = 30   # any event outside working hours
POINTS_USB = 25           # any USB connect/disconnect
POINTS_USB_AFTER_HOURS = 25   # extra when the USB event is ALSO after hours
POINTS_SUSPICIOUS_WEB = 30    # EXTRA rule (not in roadmap) - see keywords below
POINTS_EXTERNAL_EMAIL = 20    # EXTRA rule (not in roadmap) - mail to outside company

# Risk_Level cut-offs:  0-29 Low | 30-59 Medium | 60+ High
MEDIUM_FROM = 30
HIGH_FROM = 60

# Set to False to run ONLY the three roadmap rules (after-hours, USB, USB+after-hours).
ENABLE_EXTRA_RULES = True

# Words that make a web visit "suspicious" (case-insensitive, matched inside the
# website name). Based on the CERT r4.2 insider scenarios: leak sites, job sites,
# keylogger downloads. These are GUESSES: validate them with check_sites.py
# and edit freely. (Web addresses are stored as the site name only, so a keyword
# must be part of the site name, never a page path like "/jobs".)
SUSPICIOUS_WEB_KEYWORDS = [
    "wikileaks", "keylog", "refog", "spectorsoft", "softactivity", "webwatcher",
]

# Company e-mail domain in CERT r4.2. Mail to any OTHER domain counts as external.
COMPANY_EMAIL_DOMAIN = "dtaa.com"

# --------------------------------------------------------------------------
# 5. MACHINE LEARNING (Isolation Forest)
# --------------------------------------------------------------------------
# Roughly what share of user-days the forest should treat as "unusual".
IF_CONTAMINATION = 0.05
IF_N_ESTIMATORS = 200

# --------------------------------------------------------------------------
# 6. AI EXPLANATION (Claude API)
# --------------------------------------------------------------------------
# One line to change if you want a cheaper/faster model (e.g. claude-haiku-5-5).
CLAUDE_MODEL = "claude-sonnet-5-5"
# Cost control: only the top-N riskiest "High" events get an explanation.
MAX_EXPLAINED_EVENTS = 15
CONTEXT_EVENTS_BEFORE = 3      # how many preceding events Claude sees as context
SECONDS_BETWEEN_API_CALLS = 0.3


# --------------------------------------------------------------------------
# 7. LOCAL EXPLAINER (hybrid: local model + rule-based generator)
# --------------------------------------------------------------------------
# "hybrid"    = local model on Medium/High days (checked), generator on Low days
# "generator" = rule-based only (no Ollama needed)
# "claude"    = the existing Claude API explanations
EXPLAIN_ENGINE = "hybrid"
LOCAL_MODEL_NAME = "explainer-q4"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
LOCAL_MODEL_LEVELS = ("Medium", "High")              # which risk levels use the model

EXPLAIN_FALLBACK_CHAIN = ['local','template']

EXPLAIN_BACKEND = 'auto'

LOCAL_TIMEOUT_SECONDS = 90
