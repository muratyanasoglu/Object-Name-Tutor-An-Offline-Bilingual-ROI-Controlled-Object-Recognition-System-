import os
import PyInstaller.__main__

args = [
    "main.py",
    "--name=ObjectNameTutor",
    "--onefile",
    "--windowed",
    "--clean",
    "--paths=.",
    "--additional-hooks-dir=hooks",
    "--add-data=object_tutor/dict/coco_en_tr.json;object_tutor/dict",
    "--add-data=object_tutor/i18n/messages_en.json;object_tutor/i18n",
    "--add-data=object_tutor/i18n/messages_tr.json;object_tutor/i18n",
    "--add-data=object_tutor/style.qss;object_tutor",
    "--add-data=object_tutor/dict/imagenet_en_tr.json;object_tutor/dict",
    "--exclude-module=torch",
    "--exclude-module=ultralytics",
    "--hidden-import=object_tutor.gui",
    "--hidden-import=object_tutor.detector_onnx_cv2",
    "--hidden-import=object_tutor.classifier_onnx_cv2",
    "--hidden-import=object_tutor.tts",
    "--hidden-import=object_tutor.clip_fallback",
    "--hidden-import=object_tutor.config",
    "--hidden-import=object_tutor.i18n",
    "--hidden-import=object_tutor.settings_dialog",
    "--hidden-import=object_tutor.accuracy_enhancer",
    "--hidden-import=object_tutor.utils",
    "--hidden-import=object_tutor.image_enhancer",
    "--hidden-import=object_tutor.temporal_smoother",
    "--hidden-import=object_tutor.soft_nms",
    # Stage 2: Video and batch processing
    "--hidden-import=object_tutor.video_processor",
    "--hidden-import=object_tutor.batch_processor",
    "--hidden-import=object_tutor.multi_scale_detector",
    "--hidden-import=object_tutor.tta",
    "--hidden-import=object_tutor.performance_metrics",
    # Stage 3: Database and analytics
    "--hidden-import=object_tutor.database",
    "--hidden-import=object_tutor.statistics_analyzer",
    "--hidden-import=object_tutor.report_generator",
    # Stage 4: Advanced features
    "--hidden-import=object_tutor.ensemble_detector",
    "--hidden-import=object_tutor.plugin_system",
    "--hidden-import=object_tutor.model_trainer",
    "--hidden-import=object_tutor.rest_api",
    "--collect-submodules=object_tutor",
]

model_path = os.path.join("models", "yolov8n.pt")
if os.path.exists(model_path):
    args.append(f"--add-data={model_path};models")

onnx_path = os.path.join("models", "yolov8n.onnx")
if os.path.exists(onnx_path):
    args.append(f"--add-data={onnx_path};models")

mob_path = os.path.join("models", "mobilenetv2.onnx")
if os.path.exists(mob_path):
    args.append(f"--add-data={mob_path};models")
    idx_path = os.path.join("object_tutor", "dict", "imagenet_class_index.json")
    if os.path.exists(idx_path):
        args.append(f"--add-data={idx_path};object_tutor/dict")

# Ensure PyQt5 plugins are detected
args += [
    "--hidden-import=pyttsx3.drivers.sapi5",
    "--hidden-import=PyQt5.sip",
]

PyInstaller.__main__.run(args)