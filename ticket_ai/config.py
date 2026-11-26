"""Central configuration: paths and assignment/concurrency parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

DB_PATH = DATA_DIR / "db.json"
BUNDLE_PATH = MODELS_DIR / "bundle.joblib"


W_TEXT = 0.5
W_HISTORY = 0.3
W_AVAILABILITY = 0.2