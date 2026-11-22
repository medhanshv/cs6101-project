"""Atomic experiment metadata writes; no dependency on the original codebase."""
from __future__ import annotations

import json
import os
from pathlib import Path


def atomic_json_dump(value, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
