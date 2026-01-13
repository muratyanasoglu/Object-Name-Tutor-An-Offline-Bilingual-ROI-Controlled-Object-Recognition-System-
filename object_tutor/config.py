import os
import json

APP_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "ObjectNameTutor")
CONFIG_PATH = os.path.join(APP_DIR, "config.json")

DEFAULTS = {
    "primary": "en",
    "conf": 0.25,  # Lower confidence for better detection rate
    "auto_tts": False
}

def ensure_dir():
    os.makedirs(APP_DIR, exist_ok=True)

def load():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {**DEFAULTS, **data}
    except Exception:
        return DEFAULTS.copy()

def save(cfg):
    ensure_dir()
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)