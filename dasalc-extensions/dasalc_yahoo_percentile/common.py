"""Project paths and result serialization."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
MODES = ("global", "query")
RUN_MODES = ("baseline", *MODES)
NAMES = {"baseline": "Signed log1p", "global": "Log1p + Global", "query": "Log1p + Query"}
PRIMARY = "ndcg@5_excl_invalid"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def training_config():
    return read_json(ROOT / "config.json")
