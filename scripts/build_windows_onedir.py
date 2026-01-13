import os
import PyInstaller.__main__

args = [
    "main.py",
    "--name=ObjectNameTutor",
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
    "--collect-submodules=object_tutor",
]

onnx_path = os.path.join("models", "yolov8n.onnx")
if os.path.exists(onnx_path):
    args.append(f"--add-data={onnx_path};models")

mob_path = os.path.join("models", "mobilenetv2.onnx")
if os.path.exists(mob_path):
    args.append(f"--add-data={mob_path};models")
    idx_path = os.path.join("object_tutor", "dict", "imagenet_class_index.json")
    if os.path.exists(idx_path):
        args.append(f"--add-data={idx_path};object_tutor/dict")

PyInstaller.__main__.run(args)