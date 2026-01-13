import pyttsx3

class TTS:
    def __init__(self, rate=170, volume=1.0):
        self.engine = pyttsx3.init()
        self.set_rate(rate)
        self.set_volume(volume)
        self.voice_en = self._find_voice(["en", "eng", "English"]) or self.engine.getProperty("voice")
        self.voice_tr = self._find_voice(["tr", "tur", "Turkish"]) or None

    def _find_voice(self, keys):
        for v in self.engine.getProperty("voices"):
            name = (getattr(v, "name", "") or "").lower()
            lang = " ".join([str(x) for x in getattr(v, "languages", [])]).lower()
            idv = (getattr(v, "id", "") or "").lower()
            meta = f"{name} {lang} {idv}"
            if any(k in meta for k in [k.lower() for k in keys]):
                return v.id
        return None

    def set_rate(self, rate):
        self.engine.setProperty("rate", rate)

    def set_volume(self, volume):
        self.engine.setProperty("volume", volume)

    def speak(self, text, lang="en"):
        vid = self.voice_en if lang == "en" else (self.voice_tr or self.voice_en)
        self.engine.setProperty("voice", vid)
        self.engine.say(text)
        self.engine.runAndWait()

    def has_tr(self):
        return self.voice_tr is not None