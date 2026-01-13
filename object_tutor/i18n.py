import os
import json

def load_messages(lang):
    here = os.path.dirname(__file__)
    fn = os.path.join(here, "i18n", f"messages_{lang}.json")
    if not os.path.exists(fn):
        fn = os.path.join(here, "i18n", "messages_en.json")
    with open(fn, "r", encoding="utf-8") as f:
        return json.load(f)