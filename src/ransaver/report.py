"""A small results file that every step adds its headline numbers to."""
import json
from pathlib import Path


def update_summary(results_dir, section: str, values: dict):
    path = Path(results_dir) / "summary.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[section] = values
    path.write_text(json.dumps(data, indent=2, default=float))
    return path


def read_summary(results_dir) -> dict:
    path = Path(results_dir) / "summary.json"
    return json.loads(path.read_text()) if path.exists() else {}
