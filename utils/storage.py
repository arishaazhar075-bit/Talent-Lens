import json
import os

STORAGE_FILE = "data/candidates.json"


def load_candidates():
    if not os.path.exists(STORAGE_FILE):
        return []
    with open(STORAGE_FILE, "r") as f:
        return json.load(f)


def save_candidate(record):
    candidates = load_candidates()
    candidates.append(record)
    with open(STORAGE_FILE, "w") as f:
        json.dump(candidates, f, indent=2)
    return candidates


def clear_candidates():
    if os.path.exists(STORAGE_FILE):
        os.remove(STORAGE_FILE)