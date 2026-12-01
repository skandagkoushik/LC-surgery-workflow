"""Central configuration for the Alpha Surgical Safety Assistant."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PROCEDURE_PACKS_DIR = ROOT_DIR / "procedure_packs"

# Ensure key runtime directories exist
for _d in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PROCEDURE_PACKS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DEFAULT_PROCEDURE_PACK = "laparoscopic_cholecystectomy"
TARGET_FPS = 1.0
FRAME_WIDTH = 224
FRAME_HEIGHT = 224

# Cholec80 7 surgical phases (Twinanda et al., 2016)
CHOLEC80_PHASES = [
    {"id": "P1", "index": 0, "name": "Preparation"},
    {"id": "P2", "index": 1, "name": "Calot triangle dissection"},
    {"id": "P3", "index": 2, "name": "Clipping and cutting"},
    {"id": "P4", "index": 3, "name": "Gallbladder dissection"},
    {"id": "P5", "index": 4, "name": "Gallbladder packaging"},
    {"id": "P6", "index": 5, "name": "Cleaning and coagulation"},
    {"id": "P7", "index": 6, "name": "Gallbladder retraction"},
]

# Cholec80 7 surgical tools
CHOLEC80_TOOLS = [
    "Grasper",
    "Bipolar",
    "Hook",
    "Scissors",
    "Clipper",
    "Irrigator",
    "SpecimenBag",
]

EVENT_DB_PATH = DATA_DIR / "events.db"
EVENT_JSONL_PATH = DATA_DIR / "events.jsonl"
AUDIT_JSON_PATH = DATA_DIR / "audit_log.json"
AUDIT_CSV_PATH = DATA_DIR / "audit_log.csv"
TECNO_CHECKPOINT_PATH = MODELS_DIR / "tecno_baseline.pt"
EVAL_METRICS_PATH = OUTPUTS_DIR / "eval_metrics.json"
