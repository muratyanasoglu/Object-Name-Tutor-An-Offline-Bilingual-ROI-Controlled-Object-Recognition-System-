from PyQt5 import QtCore, QtWidgets

class SettingsDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, primary="en", conf=0.25, auto_tts=False, voices=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(420, 240)
        self.primary_combo = QtWidgets.QComboBox()
        self.primary_combo.addItems(["English", "Turkish"])
        self.primary_combo.setCurrentIndex(0 if primary == "en" else 1)
        self.conf_spin = QtWidgets.QDoubleSpinBox()
        self.conf_spin.setRange(0.15, 0.9)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(float(conf))
        self.auto_tts_check = QtWidgets.QCheckBox()
        self.auto_tts_check.setChecked(bool(auto_tts))
        self.voice_combo = QtWidgets.QComboBox()
        self.voice_combo.addItems(voices or [])
        btn_ok = QtWidgets.QPushButton("OK")
        btn_cancel = QtWidgets.QPushButton("Cancel")
        form = QtWidgets.QFormLayout()
        form.addRow("Primary Language", self.primary_combo)
        form.addRow("Confidence", self.conf_spin)
        form.addRow("Auto TTS", self.auto_tts_check)
        form.addRow("Voice", self.voice_combo)
        box = QtWidgets.QHBoxLayout()
        box.addStretch(1)
        box.addWidget(btn_ok)
        box.addWidget(btn_cancel)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(box)
        btn_ok.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)

    def values(self):
        return {
            "primary": "en" if self.primary_combo.currentIndex() == 0 else "tr",
            "conf": float(self.conf_spin.value()),
            "auto_tts": bool(self.auto_tts_check.isChecked()),
            "voice": self.voice_combo.currentText()
        }
