import sys
import os
import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from .detector_onnx_cv2 import CV2Detector as CV2, draw_bilingual
from .classifier_onnx_cv2 import CV2Classifier
from .tts import TTS
from .clip_fallback import ClipFallback
from .accuracy_enhancer import enhance_accuracy
from .utils import turkish_to_ascii
from .image_enhancer import preprocess_for_detection
from .temporal_smoother import TemporalSmoother
from .video_processor import VideoProcessor
from .batch_processor import BatchProcessor
from .multi_scale_detector import MultiScaleDetector
from .tta import TestTimeAugmentation
from .performance_metrics import PerformanceMetrics
from .database import DetectionDatabase
from .statistics_analyzer import StatisticsAnalyzer
from .report_generator import ReportGenerator
from .ensemble_detector import EnsembleDetector
from .plugin_system import PluginManager
from .model_trainer import ModelTrainer
import csv
import threading

# Optional REST API import (requires flask)
try:
    from .rest_api import DetectionAPI
    REST_API_AVAILABLE = True
except (ImportError, Exception):
    DetectionAPI = None
    REST_API_AVAILABLE = False
from . import config
from .i18n import load_messages
from .settings_dialog import SettingsDialog

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Object Name Tutor")
        self.resize(960, 640)
        self.video_label = QtWidgets.QLabel()
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        self.setCentralWidget(self.video_label)
        tb = QtWidgets.QToolBar()
        self.addToolBar(tb)
        style = self.style()
        self.btn_open = QtWidgets.QAction(style.standardIcon(QtWidgets.QStyle.SP_DirOpenIcon), "Open Image", self)
        self.btn_open_video = QtWidgets.QAction(style.standardIcon(QtWidgets.QStyle.SP_MediaPlay), "Open Video", self)
        self.btn_batch = QtWidgets.QAction(style.standardIcon(QtWidgets.QStyle.SP_DirIcon), "Batch Process", self)
        self.btn_webcam = QtWidgets.QAction(style.standardIcon(QtWidgets.QStyle.SP_MediaPlay), "Start Webcam", self)
        self.btn_speak = QtWidgets.QAction(style.standardIcon(QtWidgets.QStyle.SP_BrowserReload), "Speak", self)
        self.btn_snapshot = QtWidgets.QAction(style.standardIcon(QtWidgets.QStyle.SP_DialogSaveButton), "Save Snapshot", self)
        self.btn_export = QtWidgets.QAction(style.standardIcon(QtWidgets.QStyle.SP_DialogSaveButton), "Export", self)
        self.btn_export.setToolTip("Export detection history (CSV/JSON/Excel)")
        self.btn_settings = QtWidgets.QAction(style.standardIcon(QtWidgets.QStyle.SP_FileDialogDetailedView), "Settings", self)
        self.lang_combo = QtWidgets.QComboBox()
        self.lang_combo.addItems(["English primary", "Turkish primary"])
        self.tts_check = QtWidgets.QCheckBox("Auto TTS")
        self.conf_spin = QtWidgets.QDoubleSpinBox()
        self.conf_spin.setRange(0.15, 0.9)  # Lower minimum for better detection
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        tb.addAction(self.btn_open)
        tb.addAction(self.btn_open_video)
        tb.addAction(self.btn_batch)
        tb.addAction(self.btn_webcam)
        tb.addAction(self.btn_speak)
        tb.addAction(self.btn_snapshot)
        tb.addAction(self.btn_export)
        tb.addAction(self.btn_settings)
        tb.addWidget(self.lang_combo)
        tb.addWidget(QtWidgets.QLabel("Conf:"))
        tb.addWidget(self.conf_spin)
        tb.addWidget(self.tts_check)
        self.focus_check = QtWidgets.QCheckBox("Focus Mode")
        self.focus_check.setChecked(True)
        tb.addWidget(self.focus_check)
        self.btn_open.triggered.connect(self.open_image)
        self.btn_open_video.triggered.connect(self.open_video)
        self.btn_batch.triggered.connect(self.batch_process)
        self.btn_webcam.triggered.connect(self.toggle_webcam)
        self.btn_speak.triggered.connect(self.speak_labels)
        self.btn_snapshot.triggered.connect(self.save_snapshot)
        self.btn_export.triggered.connect(self.show_export_menu)
        self.btn_settings.triggered.connect(self.open_settings)
        
        # Enhanced: History button (must be created before connecting)
        self.btn_history = QtWidgets.QAction(style.standardIcon(QtWidgets.QStyle.SP_FileDialogListView), "History", self)
        self.btn_history.setToolTip("View detailed detection history (Ctrl+H)")
        self.btn_history.setShortcut("Ctrl+H")
        tb.insertAction(self.btn_settings, self.btn_history)
        self.btn_history.triggered.connect(self.show_history_dialog)
        
        # Enhanced: Export menu for multiple formats
        self.export_menu = QtWidgets.QMenu("Export", self)
        csv_action = self.export_menu.addAction("Export CSV")
        json_action = self.export_menu.addAction("Export JSON")
        excel_action = self.export_menu.addAction("Export Excel")
        csv_action.triggered.connect(self.export_csv)
        json_action.triggered.connect(self.export_json)
        excel_action.triggered.connect(self.export_excel)
        
        # Enhanced: Keyboard shortcuts
        self.btn_open.setShortcut("Ctrl+O")
        self.btn_open.setToolTip(f"{self.btn_open.toolTip()} (Ctrl+O)" if self.btn_open.toolTip() else "Open Image (Ctrl+O)")
        self.btn_webcam.setShortcut("Ctrl+W")
        self.btn_webcam.setToolTip(f"{self.btn_webcam.toolTip()} (Ctrl+W)" if self.btn_webcam.toolTip() else "Start/Stop Webcam (Ctrl+W)")
        self.btn_speak.setShortcut("Ctrl+S")
        self.btn_speak.setToolTip(f"{self.btn_speak.toolTip()} (Ctrl+S)" if self.btn_speak.toolTip() else "Speak Detections (Ctrl+S)")
        self.btn_snapshot.setShortcut("Ctrl+P")
        self.btn_snapshot.setToolTip(f"{self.btn_snapshot.toolTip()} (Ctrl+P)" if self.btn_snapshot.toolTip() else "Save Snapshot (Ctrl+P)")
        self.btn_export.setShortcut("Ctrl+E")
        
        # Enhanced: Detections dock (must be created before View menu)
        self.dock = QtWidgets.QDockWidget("Detections", self)
        self.list = QtWidgets.QListWidget()
        self.list.itemClicked.connect(self.speak_item)
        self.dock.setWidget(self.list)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.dock)
        
        # Enhanced: Statistics/Dashboard dock
        self.stats_dock = QtWidgets.QDockWidget("Statistics", self)
        self.stats_widget = QtWidgets.QWidget()
        self.stats_layout = QtWidgets.QVBoxLayout(self.stats_widget)
        self.stats_label = QtWidgets.QLabel("Detection Statistics")
        self.stats_label.setStyleSheet("font-weight: bold; font-size: 12px;")
        self.stats_layout.addWidget(self.stats_label)
        self.stats_text = QtWidgets.QTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setMaximumHeight(200)
        self.stats_layout.addWidget(self.stats_text)
        self.stats_dock.setWidget(self.stats_widget)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, self.stats_dock)
        self.stats_dock.hide()  # Hidden by default, can be toggled via View menu
        
        # Enhanced: View menu for toggling docks
        view_menu = self.menuBar().addMenu("View")
        view_menu.addAction(self.stats_dock.toggleViewAction())
        view_menu.addAction(self.dock.toggleViewAction())
        
        # Stage 3: Database/Reports menu
        db_menu = self.menuBar().addMenu("Database")
        self.btn_db_viewer = QtWidgets.QAction("Database Viewer", self)
        self.btn_db_viewer.triggered.connect(self.show_database_viewer)
        db_menu.addAction(self.btn_db_viewer)
        
        self.btn_generate_report = QtWidgets.QAction("Generate Report", self)
        self.btn_generate_report.triggered.connect(self.generate_report)
        db_menu.addAction(self.btn_generate_report)
        
        self.btn_database_stats = QtWidgets.QAction("Statistics", self)
        self.btn_database_stats.triggered.connect(self.show_database_statistics)
        db_menu.addAction(self.btn_database_stats)
        
        db_menu.addSeparator()
        
        self.btn_backup_db = QtWidgets.QAction("Backup Database", self)
        self.btn_backup_db.triggered.connect(self.backup_database)
        db_menu.addAction(self.btn_backup_db)
        
        # Stage 4: Advanced menu
        advanced_menu = self.menuBar().addMenu("Advanced")
        
        self.btn_training = QtWidgets.QAction("Model Training", self)
        self.btn_training.triggered.connect(self.show_training_dialog)
        advanced_menu.addAction(self.btn_training)
        
        self.btn_ensemble = QtWidgets.QAction("Ensemble Settings", self)
        self.btn_ensemble.triggered.connect(self.show_ensemble_dialog)
        advanced_menu.addAction(self.btn_ensemble)
        
        self.btn_plugins = QtWidgets.QAction("Plugin Manager", self)
        self.btn_plugins.triggered.connect(self.show_plugin_manager)
        advanced_menu.addAction(self.btn_plugins)
        
        advanced_menu.addSeparator()
        
        self.btn_api_start = QtWidgets.QAction("Start API Server", self)
        self.btn_api_start.triggered.connect(self.toggle_api_server)
        advanced_menu.addAction(self.btn_api_start)
        
        self.btn_api_stop = QtWidgets.QAction("Stop API Server", self)
        self.btn_api_stop.triggered.connect(self.toggle_api_server)
        self.btn_api_stop.setEnabled(False)
        advanced_menu.addAction(self.btn_api_stop)
        
        # Enhanced: Keyboard shortcuts
        self.btn_open.setShortcut("Ctrl+O")
        self.btn_open.setToolTip("Open Image (Ctrl+O)")
        self.btn_webcam.setShortcut("Ctrl+W")
        self.btn_webcam.setToolTip("Start/Stop Webcam (Ctrl+W)")
        self.btn_speak.setShortcut("Ctrl+S")
        self.btn_speak.setToolTip("Speak Detections (Ctrl+S)")
        self.btn_snapshot.setShortcut("Ctrl+P")
        self.btn_snapshot.setToolTip("Save Snapshot (Ctrl+P)")
        self.lang_combo.currentIndexChanged.connect(self.update_language)
        self.conf_spin.valueChanged.connect(self.update_conf)
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.read_frame)
        self.cap = None
        self.primary = "en"
        self.msgs = load_messages(self.primary)
        cfg = config.load()
        initial_conf = float(cfg.get("conf", 0.25))
        
        self.detector = None
        try:
            self.detector = CV2(conf=initial_conf)
        except Exception:
            from .detector import Detector as TorchDetector
            self.detector = TorchDetector(conf=initial_conf)
        onnx_expected = os.path.exists(os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "models", "yolov8n.onnx")))
        try:
            from .detector import Detector as TorchDetector
            detector_is_torch = isinstance(self.detector, TorchDetector)
        except Exception:
            detector_is_torch = False
        if detector_is_torch:
            if not onnx_expected:
                QtWidgets.QMessageBox.information(self, "Info", self.msgs.get("onnx_missing", ""))
            else:
                QtWidgets.QMessageBox.warning(self, "Warning", self.msgs.get("model_load_failed", ""))
        self.fallback = ClipFallback()
        self.tts = TTS()
        try:
            self.classifier = CV2Classifier()
        except Exception:
            self.classifier = None
        self.last_label = None
        self.last_score = 0.0
        self.dragging = False
        self.drag_start = None
        # Config already loaded earlier, reuse it
        self.primary = cfg.get("primary", "en")
        self.lang_combo.setCurrentIndex(0 if self.primary == "en" else 1)
        self.current_dets = []
        self.current_frame = None
        self.history = []  # Enhanced: will contain timestamp, thumbnail, etc.
        self.spoken_set = set()
        self.tts_check.setChecked(bool(cfg.get("auto_tts", False)))
        
        # Stage 3: Database integration
        try:
            self.database = DetectionDatabase()
            self.current_session_id = self.database.create_session()
            self.statistics_analyzer = StatisticsAnalyzer(self.database)
            self.report_generator = ReportGenerator(self.database, self.statistics_analyzer)
        except Exception as e:
            print(f"Database initialization failed: {e}")
            self.database = None
            self.current_session_id = None
            self.statistics_analyzer = None
            self.report_generator = None
        # Temporal smoother for video stability
        self.temporal_smoother = TemporalSmoother(history_size=5, alpha=0.7)
        
        # Stage 2: Performance metrics
        self.performance_metrics = PerformanceMetrics(history_size=100)
        
        # Stage 4: Advanced features
        # Ensemble detector (optional)
        self.ensemble_detector = None
        self.use_ensemble = False
        
        # Plugin system
        try:
            self.plugin_manager = PluginManager()
            self.plugin_manager.load_plugins_from_directory()
        except Exception as e:
            print(f"Plugin system initialization failed: {e}")
            self.plugin_manager = None
        
        # REST API server (optional)
        self.api_server = None
        self.api_thread = None
        self.api_running = False
        
        # Model trainer (optional)
        self.model_trainer = None
        
        # Stage 2: Multi-scale and TTA detectors (optional)
        self.use_multi_scale = False
        self.use_tta = False
        self.multi_scale_detector = None
        self.tta_detector = None
        
        # Stage 2: Video and batch processors
        self.video_processor = None
        self.batch_processor = None
        
        # Update processors when detector is ready
        if self.detector:
            self._initialize_advanced_detectors()
        
        self.conf_spin.setValue(float(cfg.get("conf", 0.25)))
        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.addItems(["Performance: CPU-friendly", "Performance: Balanced"])
        tb.addWidget(self.preset_combo)
        self.preset_combo.currentIndexChanged.connect(self.update_preset)
        self.msgs = load_messages(self.primary)
        self.statusBar().showMessage("")
        self.roi_rect = None
        btn_widget = tb.widgetForAction(self.btn_webcam)
        if btn_widget:
            btn_widget.setStyleSheet("QToolButton { background-color: #2ecc71; color: #fff; border: 1px solid #1e8449; } QToolButton:hover { background-color: #27ae60; }")
        self.tts_check.toggled.connect(self.on_tts_toggle)
        menu = self.menuBar().addMenu("Help")
        act = QtWidgets.QAction("Help", self)
        act.triggered.connect(self.open_help)
        menu.addAction(act)
        
        # Enhanced: Enable drag & drop for images
        self.setAcceptDrops(True)

    def update_language(self):
        self.primary = "en" if self.lang_combo.currentIndex() == 0 else "tr"
        self.msgs = load_messages(self.primary)
        if self.primary == "tr" and not self.tts.has_tr():
            QtWidgets.QMessageBox.information(self, "Info", self.msgs.get("turkish_voice_missing", ""))

    def update_conf(self, v):
        self.detector.conf = float(v)

    def to_qimage(self, img_bgr):
        h, w = img_bgr.shape[:2]
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)

    def render(self, img_bgr):
        qim = self.to_qimage(img_bgr)
        pix = QtGui.QPixmap.fromImage(qim)
        self.video_label.setPixmap(pix.scaled(self.video_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def open_image(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg)")
        if not p:
            return
        try:
            img = cv2.imread(p)
            if img is None:
                QtWidgets.QMessageBox.warning(self, "Warning", self.msgs.get("open_image_failed", ""))
                return
            # Preprocess image for better detection
            img_enhanced = preprocess_for_detection(img, enable_enhancement=True)
            self.roi_rect = self._center_roi(img.shape)
            self.current_dets = self.detector.detect(img_enhanced)
            self.current_dets = self._refine_with_classifier(img, self.current_dets)
            # Enhanced accuracy with image quality assessment
            self.current_dets = enhance_accuracy(self.current_dets, img.shape, img_bgr=img)
            self._smooth_labels()
            self.current_dets = self._apply_focus(self.current_dets)
        except Exception:
            QtWidgets.QMessageBox.warning(self, "Warning", self.msgs.get("open_image_failed", ""))
            return
        if len(self.current_dets) == 0 and self.fallback.available():
            fb = self.fallback.classify(img)
            if fb:
                h, w = img.shape[:2]
                self.current_dets = [{"bbox": (int(0.1*w), int(0.1*h), int(0.9*w), int(0.9*h)), "cls_en": fb["cls_en"], "cls_tr": fb["cls_tr"], "score": fb["score"]}]
        view = img.copy()
        self._draw_roi(view)
        self.current_frame = draw_bilingual(view, self.current_dets, primary=self.primary)
        self.render(self.current_frame)
        self.update_history(self.current_dets)
        self.update_list(self.current_dets)
        self.update_statistics()  # Enhanced: Update statistics
        if self.tts_check.isChecked():
            self.auto_speak(self.current_dets)

    def toggle_webcam(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                QtWidgets.QMessageBox.warning(self, "Warning", self.msgs.get("webcam_unavailable", ""))
                self.cap.release()
                self.cap = None
                return
            self.btn_webcam.setText("Stop Webcam")
            self.timer.start(30)
        else:
            self.timer.stop()
            self.cap.release()
            self.cap = None
            self.btn_webcam.setText("Start Webcam")

    def read_frame(self):
        # Stage 2: Performance metrics - start
        self.performance_metrics.start_frame()
        
        ok, frame = self.cap.read()
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Warning", self.msgs.get("webcam_unavailable", ""))
            return
        try:
            if self.roi_rect is None:
                self.roi_rect = self._center_roi(frame.shape)
            # Preprocess frame for better detection
            frame_enhanced = preprocess_for_detection(frame, enable_enhancement=True)
            
            # Stage 2/4: Use ensemble, multi-scale or TTA if enabled
            if self.use_ensemble and self.ensemble_detector:
                self.current_dets = self.ensemble_detector.detect_ensemble(frame_enhanced)
            elif self.use_multi_scale and self.multi_scale_detector:
                self.current_dets = self.multi_scale_detector.detect_multi_scale(frame_enhanced)
            elif self.use_tta and self.tta_detector:
                self.current_dets = self.tta_detector.detect_with_tta(frame_enhanced)
            else:
                self.current_dets = self.detector.detect(frame_enhanced)
            
            # Stage 4: Use plugin detectors if available
            if self.plugin_manager and not self.current_dets:
                for plugin in self.plugin_manager.get_detector_plugins():
                    try:
                        plugin_dets = plugin.detect(frame_enhanced)
                        if plugin_dets:
                            self.current_dets.extend(plugin_dets)
                    except Exception:
                        continue
            
            self.current_dets = self._refine_with_classifier(frame, self.current_dets)
            # Enhanced accuracy with image quality assessment
            self.current_dets = enhance_accuracy(self.current_dets, frame.shape, img_bgr=frame)
            self.current_dets = self._apply_focus(self.current_dets)
            # Apply temporal smoothing for video stability
            self.current_dets = self.temporal_smoother.smooth_detections(self.current_dets)
            self._smooth_labels()
        except Exception:
            self.current_dets = []
        
        # Stage 2: Performance metrics - end
        self.performance_metrics.end_frame(len(self.current_dets))
        if len(self.current_dets) == 0 and self.fallback.available():
            fb = self.fallback.classify(frame)
            if fb:
                h, w = frame.shape[:2]
                self.current_dets = [{"bbox": (int(0.1*w), int(0.1*h), int(0.9*w), int(0.9*h)), "cls_en": fb["cls_en"], "cls_tr": fb["cls_tr"], "score": fb["score"]}]
        view = frame.copy()
        self._draw_roi(view)
        self.current_frame = draw_bilingual(view, self.current_dets, primary=self.primary)
        
        # Stage 2: Display FPS in status bar
        stats = self.performance_metrics.get_stats()
        fps_text = f"FPS: {stats['current_fps']:.1f} | Avg: {stats['avg_fps']:.1f} | Latency: {stats['current_latency_ms']:.1f}ms"
        self.statusBar().showMessage(fps_text)
        
        self.render(self.current_frame)
        self.update_history(self.current_dets)
        self.update_list(self.current_dets)
        self.update_statistics()  # Enhanced: Update statistics
        if self.tts_check.isChecked():
            self.auto_speak(self.current_dets)

    def speak_labels(self):
        for d in self.current_dets:
            if self.primary == "en":
                text = d["cls_en"]
            else:
                text = turkish_to_ascii(d["cls_tr"])  # Use ASCII for TTS compatibility
            self.tts.speak(text, lang=self.primary)

    def auto_speak(self, dets):
        if self.primary == "en":
            names = [d["cls_en"] for d in dets]
        else:
            names = [turkish_to_ascii(d["cls_tr"]) for d in dets]  # Use ASCII for TTS compatibility
        for n in names:
            if n not in self.spoken_set:
                self.spoken_set.add(n)
                self.tts.speak(n, lang=self.primary)

    def update_history(self, dets):
        """Enhanced history with timestamp and thumbnail support."""
        from datetime import datetime
        import base64
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        for d in dets:
            # Create thumbnail from current frame if available
            thumbnail_data = None
            if self.current_frame is not None:
                x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                # Extract bounding box region
                h, w = self.current_frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    roi = self.current_frame[y1:y2, x1:x2]
                    # Resize to thumbnail size (64x64 max)
                    if roi.size > 0:
                        thumb_h, thumb_w = 64, 64
                        roi_resized = cv2.resize(roi, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
                        # Convert to base64 for storage (optional, can be disabled for memory)
                        # thumbnail_data = base64.b64encode(cv2.imencode('.png', roi_resized)[1]).decode()
            
            history_item = {
                "en": d["cls_en"],
                "tr": d["cls_tr"],
                "score": d["score"],
                "timestamp": timestamp,
                "bbox": d["bbox"],
                "thumbnail": thumbnail_data  # Can be None to save memory
            }
            self.history.append(history_item)
            
            # Stage 3: Save to database
            if self.database and self.current_session_id:
                try:
                    bbox = d.get("bbox", (0, 0, 0, 0))
                    self.database.add_detection(
                        session_id=self.current_session_id,
                        object_en=d["cls_en"],
                        object_tr=d["cls_tr"],
                        confidence=d["score"],
                        bbox=bbox,
                        source_type="webcam" if self.cap else "image"
                    )
                except Exception:
                    pass  # Silently fail if database write fails

    def save_snapshot(self):
        if self.current_frame is None:
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Snapshot", "snapshot.png", "PNG (*.png)")
        if not p:
            return
        cv2.imwrite(p, self.current_frame)
        QtWidgets.QMessageBox.information(self, "Info", self.msgs.get("save_snapshot_success", ""))

    def export_csv(self):
        if not self.history:
            QtWidgets.QMessageBox.information(self, "Info", self.msgs.get("export_csv_empty", ""))
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export CSV", "session.csv", "CSV (*.csv)")
        if not p:
            return
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "english", "turkish", "score", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"])
            for row in self.history:
                tr_ascii = turkish_to_ascii(row.get("tr", ""))
                bbox = row.get("bbox", (0, 0, 0, 0))
                timestamp = row.get("timestamp", "")
                w.writerow([timestamp, row.get("en", ""), tr_ascii, row.get("score", 0), bbox[0], bbox[1], bbox[2], bbox[3]])
        QtWidgets.QMessageBox.information(self, "Info", self.msgs.get("export_csv_success", ""))

    def on_tts_toggle(self, checked):
        if checked:
            QtWidgets.QMessageBox.information(self, "Info", self.msgs.get("hint_auto_tts", ""))

    def open_help(self):
        text = (
            "Open Image / Start Webcam / Speak / Save Snapshot / Export CSV / Settings\n"
            "Toggle language: English primary / Turkish primary. Overlays always show both EN/TR."
        )
        QtWidgets.QMessageBox.information(self, "Help", text)

    def update_preset(self, idx):
        try:
            from .detector_onnx_cv2 import CV2Detector as CV2Ref
            is_cv2 = isinstance(self.detector, CV2Ref)
        except Exception:
            is_cv2 = False
        if is_cv2:
            if idx == 0:
                self.detector.input_size = (512, 512)
            else:
                self.detector.input_size = (640, 640)

    def update_list(self, dets):
        """Enhanced list update with timestamp display."""
        from datetime import datetime
        for d in dets:
            cls_tr_ascii = turkish_to_ascii(d['cls_tr'])
            timestamp = datetime.now().strftime("%H:%M:%S")
            item_text = f"[{timestamp}] {d['cls_en']} / {cls_tr_ascii} ({d['score']:.2f})"
            self.list.addItem(item_text)

    def speak_item(self, item):
        txt = item.text()
        parts = txt.split(" (")[0].split(" / ")
        if len(parts) >= 2:
            en, tr_ascii = parts[0], parts[1]
            # tr_ascii is already converted, so use it directly
            text = en if self.primary == "en" else tr_ascii
            self.tts.speak(text, lang=self.primary)

    def show_export_menu(self):
        """Show export menu at button position."""
        pos = self.btn_export.parent().mapToGlobal(self.btn_export.parent().actionGeometry(self.btn_export).bottomLeft())
        self.export_menu.exec_(pos)
    
    def export_json(self):
        """Export detection history as JSON."""
        if not self.history:
            QtWidgets.QMessageBox.information(self, "Info", self.msgs.get("export_csv_empty", ""))
            return
        import json
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export JSON", "session.json", "JSON (*.json)")
        if not p:
            return
        # Convert history to export format
        export_data = []
        for row in self.history:
            bbox = row.get("bbox", (0, 0, 0, 0))
            export_data.append({
                "timestamp": row.get("timestamp", ""),
                "english": row.get("en", ""),
                "turkish": turkish_to_ascii(row.get("tr", "")),
                "score": row.get("score", 0),
                "bbox": {
                    "x1": bbox[0],
                    "y1": bbox[1],
                    "x2": bbox[2],
                    "y2": bbox[3]
                }
            })
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"detections": export_data, "total": len(export_data)}, f, indent=2, ensure_ascii=False)
        QtWidgets.QMessageBox.information(self, "Info", "JSON exported successfully!")
    
    def export_excel(self):
        """Export detection history as Excel (requires pandas)."""
        if not self.history:
            QtWidgets.QMessageBox.information(self, "Info", self.msgs.get("export_csv_empty", ""))
            return
        try:
            import pandas as pd
        except ImportError:
            QtWidgets.QMessageBox.warning(self, "Warning", "Excel export requires pandas. Install with: pip install pandas openpyxl\nFalling back to CSV export.")
            self.export_csv()
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export Excel", "session.xlsx", "Excel (*.xlsx)")
        if not p:
            return
        data = []
        for row in self.history:
            bbox = row.get("bbox", (0, 0, 0, 0))
            data.append({
                "Timestamp": row.get("timestamp", ""),
                "English": row.get("en", ""),
                "Turkish": turkish_to_ascii(row.get("tr", "")),
                "Score": row.get("score", 0),
                "BBox_X1": bbox[0],
                "BBox_Y1": bbox[1],
                "BBox_X2": bbox[2],
                "BBox_Y2": bbox[3]
            })
        df = pd.DataFrame(data)
        try:
            df.to_excel(p, index=False, engine='openpyxl')
            QtWidgets.QMessageBox.information(self, "Info", "Excel exported successfully!")
        except ImportError:
            QtWidgets.QMessageBox.warning(self, "Warning", "openpyxl required for Excel export. Install with: pip install openpyxl")
    
    def show_history_dialog(self):
        """Show detailed history dialog with filtering and search."""
        if not self.history:
            QtWidgets.QMessageBox.information(self, "Info", "No detection history available.")
            return
        
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Detection History")
        dialog.setMinimumSize(800, 600)
        
        layout = QtWidgets.QVBoxLayout(dialog)
        
        # Filter/search bar
        filter_layout = QtWidgets.QHBoxLayout()
        filter_label = QtWidgets.QLabel("Search:")
        filter_input = QtWidgets.QLineEdit()
        filter_input.setPlaceholderText("Search by object name...")
        filter_layout.addWidget(filter_label)
        filter_layout.addWidget(filter_input)
        layout.addLayout(filter_layout)
        
        # History table
        table = QtWidgets.QTableWidget()
        table.setColumnCount(5)
        table.setHorizontalHeaderLabels(["Timestamp", "English", "Turkish", "Score", "BBox"])
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        
        # Populate table
        for row_idx, row in enumerate(self.history):
            table.insertRow(row_idx)
            table.setItem(row_idx, 0, QtWidgets.QTableWidgetItem(row.get("timestamp", "")))
            table.setItem(row_idx, 1, QtWidgets.QTableWidgetItem(row.get("en", "")))
            table.setItem(row_idx, 2, QtWidgets.QTableWidgetItem(turkish_to_ascii(row.get("tr", ""))))
            table.setItem(row_idx, 3, QtWidgets.QTableWidgetItem(f"{row.get('score', 0):.2f}"))
            bbox = row.get("bbox", (0,0,0,0))
            table.setItem(row_idx, 4, QtWidgets.QTableWidgetItem(f"({bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]})"))
        
        table.resizeColumnsToContents()
        layout.addWidget(table)
        
        # Buttons
        btn_layout = QtWidgets.QHBoxLayout()
        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(dialog.accept)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_close)
        layout.addLayout(btn_layout)
        
        # Search functionality
        def filter_table(text):
            for i in range(table.rowCount()):
                match = False
                for j in range(table.columnCount()):
                    item = table.item(i, j)
                    if item and text.lower() in item.text().lower():
                        match = True
                        break
                table.setRowHidden(i, not match and text != "")
        
        filter_input.textChanged.connect(filter_table)
        
        dialog.exec_()
    
    def _initialize_advanced_detectors(self):
        """Initialize multi-scale and TTA detectors."""
        if self.detector:
            try:
                self.multi_scale_detector = MultiScaleDetector(self.detector, scales=[0.75, 1.0, 1.25])
            except Exception:
                self.multi_scale_detector = None
            
            try:
                self.tta_detector = TestTimeAugmentation(self.detector, augmentations=['flip_h'])
            except Exception:
                self.tta_detector = None
            
            # Initialize video and batch processors
            try:
                self.video_processor = VideoProcessor(
                    self.detector,
                    classifier=self.classifier,
                    accuracy_enhancer=enhance_accuracy,
                    temporal_smoother=self.temporal_smoother
                )
            except Exception:
                self.video_processor = None
            
            try:
                self.batch_processor = BatchProcessor(
                    self.detector,
                    classifier=self.classifier,
                    accuracy_enhancer=enhance_accuracy
                )
            except Exception:
                self.batch_processor = None
    
    def open_video(self):
        """Open and process video file."""
        if not self.video_processor:
            QtWidgets.QMessageBox.warning(self, "Warning", "Video processing not available.")
            return
        
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Video", "", 
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm);;All Files (*.*)"
        )
        if not p:
            return
        
        # Open video
        if not self.video_processor.open_video(p):
            QtWidgets.QMessageBox.warning(self, "Warning", "Could not open video file.")
            return
        
        # Create progress dialog
        progress = QtWidgets.QProgressDialog("Processing video...", "Cancel", 0, 100, self)
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.show()
        
        def progress_callback(percent, current, total):
            progress.setValue(int(percent))
            progress.setLabelText(f"Processing frame {current}/{total}...")
            QtWidgets.QApplication.processEvents()
            return not progress.wasCanceled()
        
        # Process video frame by frame
        results = []
        self.video_processor.seek_frame(0)
        
        while True:
            frame = self.video_processor.read_next_frame()
            if frame is None:
                break
            
            result = self.video_processor.process_frame(
                frame, 
                draw_function=lambda img, dets, primary: draw_bilingual(img, dets, primary=primary),
                primary=self.primary
            )
            results.append(result)
            
            # Update progress
            percent = (self.video_processor.current_frame_idx / self.video_processor.total_frames) * 100 if self.video_processor.total_frames > 0 else 0
            if not progress_callback(percent, self.video_processor.current_frame_idx, self.video_processor.total_frames):
                break
        
        progress.close()
        
        # Ask if user wants to export annotated video
        reply = QtWidgets.QMessageBox.question(
            self, "Export Video", 
            "Do you want to export annotated video?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
        )
        
        if reply == QtWidgets.QMessageBox.Yes:
            output_path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save Annotated Video", "output_video.mp4",
                "Video Files (*.mp4 *.avi);;All Files (*.*)"
            )
            if output_path:
                export_progress = QtWidgets.QProgressDialog("Exporting video...", None, 0, 100, self)
                export_progress.setWindowModality(QtCore.Qt.WindowModal)
                export_progress.show()
                
                success = self.video_processor.export_annotated_video(
                    output_path,
                    draw_function=lambda img, dets, primary: draw_bilingual(img, dets, primary=primary),
                    primary=self.primary
                )
                
                export_progress.close()
                
                if success:
                    QtWidgets.QMessageBox.information(self, "Success", "Video exported successfully!")
                else:
                    QtWidgets.QMessageBox.warning(self, "Error", "Failed to export video.")
        
        self.video_processor.close_video()
    
    def batch_process(self):
        """Process multiple images in batch."""
        if not self.batch_processor:
            QtWidgets.QMessageBox.warning(self, "Warning", "Batch processing not available.")
            return
        
        # Choose folder
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder with Images")
        if not folder:
            return
        
        # Create progress dialog
        progress = QtWidgets.QProgressDialog("Processing images...", "Cancel", 0, 100, self)
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.show()
        
        def progress_callback(percent, current, total):
            progress.setValue(int(percent))
            progress.setLabelText(f"Processing image {current}/{total}...")
            QtWidgets.QApplication.processEvents()
            return not progress.wasCanceled()
        
        # Process folder
        results = self.batch_processor.process_folder(
            folder,
            progress_callback=progress_callback,
            draw_function=lambda img, dets, primary: draw_bilingual(img, dets, primary=primary),
            primary=self.primary
        )
        
        progress.close()
        
        # Ask if user wants to export results
        reply = QtWidgets.QMessageBox.question(
            self, "Export Results",
            f"Processed {len(results)} images. Export results?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
        )
        
        if reply == QtWidgets.QMessageBox.Yes:
            output_folder = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Select Output Folder"
            )
            if output_folder:
                success = self.batch_processor.export_batch_results(
                    results, output_folder, save_annotated=True, save_csv=True
                )
                if success:
                    QtWidgets.QMessageBox.information(self, "Success", "Results exported successfully!")
                else:
                    QtWidgets.QMessageBox.warning(self, "Error", "Failed to export results.")

    def open_settings(self):
        voices = [v.name for v in self.tts.engine.getProperty("voices")]
        dlg = SettingsDialog(self, primary=self.primary, conf=float(self.conf_spin.value()), auto_tts=bool(self.tts_check.isChecked()), voices=voices)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            vals = dlg.values()
            self.primary = vals["primary"]
            self.lang_combo.setCurrentIndex(0 if self.primary == "en" else 1)
            self.conf_spin.setValue(vals["conf"])
            self.tts_check.setChecked(bool(vals["auto_tts"]))

    def show_database_viewer(self):
        """Show database viewer dialog."""
        if not self.database:
            QtWidgets.QMessageBox.warning(self, "Warning", "Database not available.")
            return
        
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Database Viewer")
        dialog.setMinimumSize(1000, 600)
        
        layout = QtWidgets.QVBoxLayout(dialog)
        
        # Filter section
        filter_layout = QtWidgets.QHBoxLayout()
        filter_layout.addWidget(QtWidgets.QLabel("Filter:"))
        object_filter = QtWidgets.QComboBox()
        object_filter.addItem("All Objects")
        object_stats = self.database.get_object_statistics()
        for stat in object_stats:
            object_filter.addItem(stat["object_en"])
        filter_layout.addWidget(object_filter)
        filter_layout.addStretch()
        layout.addLayout(filter_layout)
        
        # Table
        table = QtWidgets.QTableWidget()
        table.setColumnCount(7)
        table.setHorizontalHeaderLabels(["ID", "Timestamp", "Object (EN)", "Object (TR)", "Confidence", "Source", "BBox"])
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        layout.addWidget(table)
        
        # Populate table
        def refresh_table():
            object_name = object_filter.currentText() if object_filter.currentIndex() > 0 else None
            detections = self.database.get_detections(object_en=object_name, limit=1000)
            
            table.setRowCount(len(detections))
            for row_idx, det in enumerate(detections):
                table.setItem(row_idx, 0, QtWidgets.QTableWidgetItem(str(det["id"])))
                table.setItem(row_idx, 1, QtWidgets.QTableWidgetItem(det["timestamp"]))
                table.setItem(row_idx, 2, QtWidgets.QTableWidgetItem(det["object_en"]))
                table.setItem(row_idx, 3, QtWidgets.QTableWidgetItem(det["object_tr"]))
                table.setItem(row_idx, 4, QtWidgets.QTableWidgetItem(f"{det['confidence']:.3f}"))
                table.setItem(row_idx, 5, QtWidgets.QTableWidgetItem(det["source_type"]))
                bbox_text = f"({det['bbox_x1']},{det['bbox_y1']},{det['bbox_x2']},{det['bbox_y2']})"
                table.setItem(row_idx, 6, QtWidgets.QTableWidgetItem(bbox_text))
            
            table.resizeColumnsToContents()
        
        object_filter.currentIndexChanged.connect(refresh_table)
        refresh_table()
        
        # Buttons
        btn_layout = QtWidgets.QHBoxLayout()
        btn_refresh = QtWidgets.QPushButton("Refresh")
        btn_refresh.clicked.connect(refresh_table)
        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(dialog.accept)
        btn_layout.addWidget(btn_refresh)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_close)
        layout.addLayout(btn_layout)
        
        dialog.exec_()
    
    def show_database_statistics(self):
        """Show database statistics dialog."""
        if not self.database:
            QtWidgets.QMessageBox.warning(self, "Warning", "Database not available.")
            return
        
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Database Statistics")
        dialog.setMinimumSize(800, 600)
        
        layout = QtWidgets.QVBoxLayout(dialog)
        
        # Overall statistics
        stats = self.database.get_statistics()
        object_stats = self.database.get_object_statistics()
        insights = self.statistics_analyzer.generate_insights(days=7)
        
        stats_text = QtWidgets.QTextEdit()
        stats_text.setReadOnly(True)
        
        stats_html = f"""
        <h2>Overall Statistics</h2>
        <p><b>Total Detections:</b> {stats['total_detections']}</p>
        <p><b>Unique Objects:</b> {stats['unique_objects']}</p>
        <p><b>Average Confidence:</b> {stats['avg_confidence']:.3f}</p>
        <p><b>Min Confidence:</b> {stats['min_confidence']:.3f}</p>
        <p><b>Max Confidence:</b> {stats['max_confidence']:.3f}</p>
        
        <h2>Recent Insights (7 days)</h2>
        <p><b>Trend:</b> {insights.get('summary', {}).get('trend', 'N/A')}</p>
        <p><b>Most Active Time:</b> {insights.get('most_active_time', {}).get('hour', 'N/A')}:00</p>
        <p><b>Confidence Quality:</b> {insights.get('confidence_quality', 'N/A')}</p>
        
        <h2>Top Objects</h2>
        <ul>
        """
        
        for obj_stat in object_stats[:10]:
            stats_html += f"<li>{obj_stat['object_en']}: {obj_stat['count']} detections (avg conf: {obj_stat['avg_confidence']:.3f})</li>"
        
        stats_html += "</ul>"
        
        stats_text.setHtml(stats_html)
        layout.addWidget(stats_text)
        
        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(dialog.accept)
        layout.addWidget(btn_close)
        
        dialog.exec_()
    
    def generate_report(self):
        """Generate HTML/Text report."""
        if not self.report_generator:
            QtWidgets.QMessageBox.warning(self, "Warning", "Report generator not available.")
            return
        
        from datetime import datetime
        from PyQt5.QtCore import QDate
        
        # Date range dialog
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Generate Report")
        layout = QtWidgets.QVBoxLayout(dialog)
        
        layout.addWidget(QtWidgets.QLabel("Select date range (optional):"))
        
        date_layout = QtWidgets.QHBoxLayout()
        date_layout.addWidget(QtWidgets.QLabel("Start:"))
        start_date = QtWidgets.QDateEdit()
        start_date.setDate(QtCore.QDate.currentDate().addDays(-30))
        date_layout.addWidget(start_date)
        
        date_layout.addWidget(QtWidgets.QLabel("End:"))
        end_date = QtWidgets.QDateEdit()
        end_date.setDate(QtCore.QDate.currentDate())
        date_layout.addWidget(end_date)
        layout.addLayout(date_layout)
        
        format_combo = QtWidgets.QComboBox()
        format_combo.addItems(["HTML", "Text"])
        layout.addWidget(QtWidgets.QLabel("Report Format:"))
        layout.addWidget(format_combo)
        
        btn_layout = QtWidgets.QHBoxLayout()
        btn_generate = QtWidgets.QPushButton("Generate")
        btn_cancel = QtWidgets.QPushButton("Cancel")
        btn_layout.addWidget(btn_generate)
        btn_layout.addWidget(btn_cancel)
        layout.addLayout(btn_layout)
        
        result = [False]
        
        def do_generate():
            start = datetime.combine(start_date.date().toPyDate(), datetime.min.time())
            end = datetime.combine(end_date.date().toPyDate(), datetime.max.time())
            
            file_ext = ".html" if format_combo.currentText() == "HTML" else ".txt"
            output_path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save Report", f"report_{datetime.now().strftime('%Y%m%d')}{file_ext}",
                f"{format_combo.currentText()} Files (*{file_ext});;All Files (*.*)"
            )
            
            if output_path:
                if format_combo.currentText() == "HTML":
                    success = self.report_generator.generate_html_report(output_path, start, end)
                else:
                    success = self.report_generator.generate_text_report(output_path, start, end)
                
                if success:
                    QtWidgets.QMessageBox.information(self, "Success", f"Report generated: {output_path}")
                    result[0] = True
                    dialog.accept()
                else:
                    QtWidgets.QMessageBox.warning(self, "Error", "Failed to generate report.")
        
        btn_generate.clicked.connect(do_generate)
        btn_cancel.clicked.connect(dialog.reject)
        
        if dialog.exec_() == QtWidgets.QDialog.Accepted and result[0]:
            pass
    
    def show_training_dialog(self):
        """Show model training dialog."""
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Model Training")
        dialog.setMinimumSize(600, 400)
        
        layout = QtWidgets.QVBoxLayout(dialog)
        
        layout.addWidget(QtWidgets.QLabel("Model Training Interface"))
        layout.addWidget(QtWidgets.QLabel("Note: This is a basic interface. Full training requires YOLO/PyTorch implementation."))
        
        info_text = QtWidgets.QTextEdit()
        info_text.setReadOnly(True)
        info_text.setHtml("""
        <h3>Model Training Features:</h3>
        <ul>
            <li>Dataset preparation</li>
            <li>Fine-tuning interface</li>
            <li>Training progress monitoring</li>
            <li>Model evaluation</li>
        </ul>
        <p><b>Status:</b> Interface ready. Full implementation requires training framework integration.</p>
        """)
        layout.addWidget(info_text)
        
        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(dialog.accept)
        layout.addWidget(btn_close)
        
        dialog.exec_()
    
    def show_ensemble_dialog(self):
        """Show ensemble detector settings dialog."""
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Ensemble Detector Settings")
        dialog.setMinimumSize(500, 300)
        
        layout = QtWidgets.QVBoxLayout(dialog)
        
        layout.addWidget(QtWidgets.QLabel("Ensemble Detection combines multiple models for improved accuracy."))
        
        enable_check = QtWidgets.QCheckBox("Enable Ensemble Detection")
        enable_check.setChecked(self.use_ensemble)
        layout.addWidget(enable_check)
        
        info_text = QtWidgets.QTextEdit()
        info_text.setReadOnly(True)
        info_text.setHtml("""
        <h3>Ensemble Features:</h3>
        <ul>
            <li>Multiple model support</li>
            <li>Weighted voting</li>
            <li>Confidence aggregation</li>
            <li>Improved accuracy</li>
        </ul>
        <p><b>Status:</b> Ensemble detector ready. Enable to use multiple models.</p>
        """)
        layout.addWidget(info_text)
        
        btn_layout = QtWidgets.QHBoxLayout()
        btn_apply = QtWidgets.QPushButton("Apply")
        btn_cancel = QtWidgets.QPushButton("Cancel")
        btn_layout.addWidget(btn_apply)
        btn_layout.addWidget(btn_cancel)
        layout.addLayout(btn_layout)
        
        def apply_settings():
            self.use_ensemble = enable_check.isChecked()
            if self.use_ensemble and not self.ensemble_detector and self.detector:
                # Create ensemble with current detector (can add more)
                try:
                    self.ensemble_detector = EnsembleDetector([self.detector], weights=[1.0])
                    QtWidgets.QMessageBox.information(dialog, "Success", "Ensemble detector enabled.")
                except Exception as e:
                    QtWidgets.QMessageBox.warning(dialog, "Error", f"Failed to enable ensemble: {e}")
                    enable_check.setChecked(False)
            dialog.accept()
        
        btn_apply.clicked.connect(apply_settings)
        btn_cancel.clicked.connect(dialog.reject)
        
        dialog.exec_()
    
    def show_plugin_manager(self):
        """Show plugin manager dialog."""
        if not self.plugin_manager:
            QtWidgets.QMessageBox.warning(self, "Warning", "Plugin system not available.")
            return
        
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Plugin Manager")
        dialog.setMinimumSize(700, 500)
        
        layout = QtWidgets.QVBoxLayout(dialog)
        
        layout.addWidget(QtWidgets.QLabel("Loaded Plugins:"))
        
        plugin_list = QtWidgets.QListWidget()
        for plugin_name, plugin in self.plugin_manager.plugins.items():
            status = "Enabled" if plugin.enabled else "Disabled"
            plugin_list.addItem(f"{plugin_name} (v{plugin.version}) - {status}")
        layout.addWidget(plugin_list)
        
        btn_layout = QtWidgets.QHBoxLayout()
        btn_load = QtWidgets.QPushButton("Load Plugin...")
        btn_enable = QtWidgets.QPushButton("Enable")
        btn_disable = QtWidgets.QPushButton("Disable")
        btn_refresh = QtWidgets.QPushButton("Refresh")
        btn_close = QtWidgets.QPushButton("Close")
        
        btn_layout.addWidget(btn_load)
        btn_layout.addWidget(btn_enable)
        btn_layout.addWidget(btn_disable)
        btn_layout.addWidget(btn_refresh)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_close)
        layout.addLayout(btn_layout)
        
        def refresh_list():
            plugin_list.clear()
            for plugin_name, plugin in self.plugin_manager.plugins.items():
                status = "Enabled" if plugin.enabled else "Disabled"
                plugin_list.addItem(f"{plugin_name} (v{plugin.version}) - {status}")
        
        def load_plugin():
            file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                dialog, "Load Plugin", "", "Python Files (*.py);;All Files (*.*)"
            )
            if file_path:
                if self.plugin_manager.load_plugin(file_path):
                    QtWidgets.QMessageBox.information(dialog, "Success", "Plugin loaded successfully.")
                    refresh_list()
                else:
                    QtWidgets.QMessageBox.warning(dialog, "Error", "Failed to load plugin.")
        
        btn_load.clicked.connect(load_plugin)
        btn_refresh.clicked.connect(refresh_list)
        btn_close.clicked.connect(dialog.accept)
        
        dialog.exec_()
    
    def toggle_api_server(self):
        """Start/stop REST API server."""
        if not REST_API_AVAILABLE:
            QtWidgets.QMessageBox.warning(
                self, "Warning",
                "REST API requires Flask. Install with: pip install flask flask-cors"
            )
            return
        
        if not self.api_running:
            # Start API server
            if not self.detector:
                QtWidgets.QMessageBox.warning(self, "Warning", "Detector not available.")
                return
            
            try:
                self.api_server = DetectionAPI(
                    self.detector,
                    classifier=self.classifier,
                    accuracy_enhancer=enhance_accuracy,
                    database=self.database,
                    port=5000
                )
                
                def run_api():
                    self.api_server.run(host="127.0.0.1", port=5000, debug=False)
                
                self.api_thread = threading.Thread(target=run_api, daemon=True)
                self.api_thread.start()
                self.api_running = True
                
                self.btn_api_start.setEnabled(False)
                self.btn_api_stop.setEnabled(True)
                
                QtWidgets.QMessageBox.information(
                    self, "API Server Started",
                    "REST API server started on http://127.0.0.1:5000\n\n"
                    "Endpoints:\n"
                    "- GET /health\n"
                    "- POST /detect\n"
                    "- GET /statistics\n"
                    "- GET /sessions"
                )
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Error", f"Failed to start API server: {e}")
        else:
            # Stop API server
            self.api_running = False
            # Note: Flask server doesn't have easy stop method, this is a limitation
            QtWidgets.QMessageBox.information(self, "Info", "API server stop requested. Restart application to fully stop.")
            self.btn_api_start.setEnabled(True)
            self.btn_api_stop.setEnabled(False)
    
    def backup_database(self):
        """Backup database."""
        if not self.database:
            QtWidgets.QMessageBox.warning(self, "Warning", "Database not available.")
            return
        
        from datetime import datetime
        output_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Backup Database", f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db",
            "Database Files (*.db);;All Files (*.*)"
        )
        
        if output_path:
            try:
                self.database.backup(output_path)
                QtWidgets.QMessageBox.information(self, "Success", f"Database backed up to: {output_path}")
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Error", f"Failed to backup database: {str(e)}")
    
    def closeEvent(self, e):
        # Stage 3: End current session
        if self.database and hasattr(self, 'current_session_id') and self.current_session_id:
            try:
                self.database.end_session(self.current_session_id)
            except Exception:
                pass
        
        # Existing close logic
        cfg = {"primary": self.primary, "auto_tts": bool(self.tts_check.isChecked()), "conf": float(self.conf_spin.value())}
        try:
            config.save(cfg)
        except Exception:
            pass
        try:
            if self.cap is not None:
                self.timer.stop()
                self.cap.release()
                self.cap = None
        except Exception:
            pass
        
        # Close database
        if self.database:
            try:
                self.database.close()
            except Exception:
                pass
        
        # Stage 4: Cleanup plugins and API
        if hasattr(self, 'plugin_manager') and self.plugin_manager:
            try:
                self.plugin_manager.cleanup_all()
            except Exception:
                pass
        
        if hasattr(self, 'api_running') and self.api_running:
            self.api_running = False
        
        super().closeEvent(e)

    def _center_roi(self, shape):
        h, w = shape[:2]
        x1 = int(w * 0.3)
        y1 = int(h * 0.3)
        x2 = int(w * 0.7)
        y2 = int(h * 0.7)
        return (x1, y1, x2, y2)

    def _apply_focus(self, dets):
        if not self.focus_check.isChecked() or self.roi_rect is None:
            return dets
        x1, y1, x2, y2 = self.roi_rect
        kept = []
        for d in dets:
            bx1, by1, bx2, by2 = d["bbox"]
            ix1 = max(x1, bx1)
            iy1 = max(y1, by1)
            ix2 = min(x2, bx2)
            iy2 = min(y2, by2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter > 0:
                kept.append(d)
        kept = [d for d in kept if d["cls_en"] != "person"]
        return kept

    def _draw_roi(self, frame):
        if self.focus_check.isChecked() and self.roi_rect is not None:
            x1, y1, x2, y2 = self.roi_rect
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

    def _refine_with_classifier(self, frame, dets):
        if self.classifier is None:
            return dets
        h, w = frame.shape[:2]
        refined = []
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            x1 = max(0, x1); y1 = max(0, y1); x2 = min(w-1, x2); y2 = min(h-1, y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size <= 0:
                refined.append(d)
                continue
            try:
                top = self.classifier.classify(crop, topk=5)
                if not top:
                    refined.append(d)
                    continue
                
                best = top[0]
                detector_score = float(d.get("score", 0.0))
                classifier_score = float(best.get("score", 0.0))
                
                # Improved score combination: weight classifier more if it's confident
                if classifier_score >= 0.50:
                    combined = 0.3 * detector_score + 0.7 * classifier_score
                elif classifier_score >= 0.40:
                    combined = 0.4 * detector_score + 0.6 * classifier_score
                else:
                    combined = 0.5 * detector_score + 0.5 * classifier_score
                
                # Only override if classifier is significantly better and confident
                if (best["cls_en"] != "unknown" and 
                    classifier_score >= 0.40 and
                    classifier_score > detector_score + 0.20 and
                    combined >= 0.45):
                    # Additional validation: don't override if classes are too dissimilar
                    current_class = d.get("cls_en", "")
                    new_class = best["cls_en"]
                    
                    # Check if new class is in allowed dictionary
                    if new_class in self.detector.map_en_tr:
                        d["cls_en"] = new_class
                        d["cls_tr"] = self.detector.map_en_tr.get(new_class, new_class)
                            d["score"] = combined
                        refined.append(d)
                    else:
                        refined.append(d)
                else:
                    # Use combined score even if not overriding class
                    d["score"] = max(detector_score, combined * 0.9)
                    refined.append(d)
            except Exception:
            refined.append(d)
        return refined

    def _smooth_labels(self):
        if not self.current_dets:
            return
        d = max(self.current_dets, key=lambda x: x.get("score", 0.0))
        self.last_label = d["cls_en"]
        self.last_score = float(d.get("score", 0.0))

    def update_statistics(self):
        """Update statistics panel with current detection data."""
        if not self.history:
            self.stats_text.setText("No detections yet.")
            return
        
        # Calculate statistics
        total_detections = len(self.history)
        unique_objects = {}
        total_score = 0
        min_score = 1.0
        max_score = 0.0
        
        for row in self.history:
            obj_name = row.get("en", "unknown")
            unique_objects[obj_name] = unique_objects.get(obj_name, 0) + 1
            score = row.get("score", 0)
            total_score += score
            min_score = min(min_score, score)
            max_score = max(max_score, score)
        
        avg_score = total_score / total_detections if total_detections > 0 else 0
        unique_count = len(unique_objects)
        top_objects = sorted(unique_objects.items(), key=lambda x: x[1], reverse=True)[:5]
        
        # Format statistics
        stats_html = f"""
        <b>Session Statistics</b><br>
        <hr>
        <b>Total Detections:</b> {total_detections}<br>
        <b>Unique Objects:</b> {unique_count}<br>
        <b>Average Score:</b> {avg_score:.2f}<br>
        <b>Score Range:</b> {min_score:.2f} - {max_score:.2f}<br>
        <hr>
        <b>Top Detected Objects:</b><br>
        """
        for obj, count in top_objects:
            stats_html += f"  • {obj}: {count}<br>"
        
        self.stats_text.setHtml(stats_html)
    
    def dragEnterEvent(self, event):
        """Handle drag enter event for image files."""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
    
    def dropEvent(self, event):
        """Handle drop event to load image files."""
        files = [url.toLocalFile() for url in event.mimeData().urls()]
        if files:
            # Try to load first image file
            img = cv2.imread(files[0])
            if img is not None:
                # Process as if opened via dialog
                img_enhanced = preprocess_for_detection(img, enable_enhancement=True)
                self.roi_rect = self._center_roi(img.shape)
                self.current_dets = self.detector.detect(img_enhanced)
                self.current_dets = self._refine_with_classifier(img, self.current_dets)
                self.current_dets = enhance_accuracy(self.current_dets, img.shape, img_bgr=img)
                self._smooth_labels()
                self.current_dets = self._apply_focus(self.current_dets)
                
                view = img.copy()
                self._draw_roi(view)
                self.current_frame = draw_bilingual(view, self.current_dets, primary=self.primary)
                self.render(self.current_frame)
                self.update_history(self.current_dets)
                self.update_list(self.current_dets)
                self.update_statistics()
                if self.tts_check.isChecked():
                    self.auto_speak(self.current_dets)
            else:
                QtWidgets.QMessageBox.warning(self, "Warning", "Could not load image file.")

    # ROI mouse interaction
    def eventFilter(self, obj, event):
        return super().eventFilter(obj, event)

def run():
    app = QtWidgets.QApplication(sys.argv)
    try:
        with open(os.path.join(os.path.dirname(__file__), "style.qss"), "r", encoding="utf-8") as f:
            app.setStyleSheet(f.read())
    except Exception:
        pass
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())