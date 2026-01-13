# Object Name Tutor

An offline, privacy-preserving desktop application for bilingual (English-Turkish) vocabulary learning through real-time object recognition. Built with YOLOv8n and MobileNetV2, running entirely on CPU without requiring GPU or internet connectivity.

## 🎯 Overview

Object Name Tutor is a desktop application designed to help users learn vocabulary by recognizing everyday objects in real-time. The system uses a two-stage detector-classifier architecture to provide accurate, bilingual object identification with complete privacy—all processing happens locally on your device.

### Key Features

- **🔒 Privacy-First**: Complete offline operation with no data transmission
- **🌐 Bilingual Support**: English-Turkish vocabulary learning with dual-language overlays
- **🎯 ROI-Controlled Detection**: Focus Mode for user-controlled object selection
- **⚡ Real-Time Performance**: 30+ FPS on CPU-only hardware
- **🎨 Advanced Preprocessing**: Adaptive brightness, CLAHE enhancement, and noise reduction
- **📊 Accuracy Enhancement**: Multi-stage filtering to minimize false positives
- **🎤 Text-to-Speech**: Optional TTS in both languages
- **📸 Image & Webcam Support**: Process images or use live webcam feed

## 🏗️ Architecture

The system employs a sophisticated two-stage vision pipeline:

1. **Detection Stage**: YOLOv8n (nano) for efficient object localization
2. **Classification Stage**: MobileNetV2 for refined classification of ambiguous detections
3. **Accuracy Enhancement Module**: Class-specific thresholds, geometric validation, conflict resolution
4. **Preprocessing Pipeline**: Adaptive brightness adjustment, CLAHE, and edge-preserving denoising

### Technology Stack

- **Deep Learning**: YOLOv8n, MobileNetV2 (ONNX format)
- **Computer Vision**: OpenCV DNN backend
- **GUI**: PyQt5
- **Text-to-Speech**: pyttsx3
- **Deployment**: ONNX Runtime for CPU-only inference

## 📋 Requirements

- **OS**: Windows 10/11
- **Python**: 3.10 or higher
- **RAM**: 4GB minimum (8GB recommended)
- **CPU**: Any modern x64 processor (Intel Core i5 or equivalent recommended)
- **Webcam**: Optional, for live detection
- **Models**: Download YOLOv8n and MobileNetV2 ONNX models (see Installation)

## 🚀 Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/boran-project.git
cd boran-project
```

### Step 2: Create Virtual Environment

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Models

Download the required ONNX models and place them in the `models/` directory:

- `yolov8n.onnx` - YOLOv8 nano model for object detection
- `mobilenetv2.onnx` - MobileNetV2 model for classification

**Note**: Model files are not included in the repository due to size. You can:
- Export models from PyTorch/Ultralytics
- Download pre-converted ONNX models from model repositories
- Use the provided export scripts in `scripts/`

### Step 5: Run the Application

```bash
python main.py
```

## 📦 Building Executable (Windows)

To create a standalone Windows executable:

```bash
pip install pyinstaller
python scripts\build_windows.py
```

The executable will be created in the `dist/` directory. You can distribute `ObjectNameTutor.exe` along with the `models/` folder (if models are not embedded).

## 🎮 Usage

### Main Interface

- **Open Image**: Load and process image files (JPG, PNG, etc.)
- **Start/Stop Webcam**: Toggle live camera feed
- **Speak**: Manually trigger text-to-speech for detected objects
- **Save Snapshot**: Capture current frame with detections
- **Export CSV**: Export detection results to CSV file
- **Settings**: Configure confidence thresholds, TTS options, and more

### Focus Mode

Enable Focus Mode to:
- Draw custom ROI (Region of Interest) regions
- Use hand-proximal heuristics for automatic ROI selection
- Suppress background objects and "person" class detections
- Increase single-object focus for better learning experience

### Language Settings

- Toggle primary language (English/Turkish) for UI and speech
- Overlay always displays both languages simultaneously
- Configure auto TTS in Settings dialog

## 🔧 Configuration

Settings are persisted in `%APPDATA%/ObjectNameTutor/config.json`. You can modify:

- Confidence thresholds (global and class-specific)
- TTS language and auto-play options
- Preprocessing parameters
- Focus Mode settings
- Display preferences

## 🛠️ Extending Vocabulary

### Custom Object Classes

Edit `object_tutor/dict/coco_en_tr.json` to add custom object mappings:

```json
{
  "class_id": {
    "en": "English Name",
    "tr": "Türkçe İsim"
  }
}
```

### Adding New Classes

1. Retrain YOLOv8n with your custom dataset
2. Export to ONNX format
3. Update the class dictionary files
4. Adjust confidence thresholds if needed

## 🐛 Troubleshooting

### Missing ONNX Models

**Error**: Model file not found

**Solution**: 
- Ensure `models/yolov8n.onnx` and `models/mobilenetv2.onnx` exist
- Check file paths in `object_tutor/config.py`
- Rebuild executable with models embedded

### Webcam Not Working

**Error**: Cannot access webcam

**Solution**:
- Close other applications using the camera
- Check camera permissions in Windows Settings
- Try restarting the application

### No Turkish TTS Voice

**Error**: Turkish voice unavailable

**Solution**:
- Install Turkish SAPI voice pack
- Application will fallback to English voice with notification
- Configure TTS settings in Settings dialog

### Low Performance

**Issue**: Slow frame rate

**Solution**:
- Close unnecessary background applications
- Reduce image resolution in Settings
- Disable accuracy enhancement module for faster processing
- Ensure CPU is not throttled (check power settings)

## 📚 Project Structure

```
boran-project/
├── main.py                 # Application entry point
├── object_tutor/          # Core application modules
│   ├── detector_onnx_cv2.py    # YOLOv8n detector
│   ├── classifier_onnx_cv2.py  # MobileNetV2 classifier
│   ├── accuracy_enhancer.py    # Accuracy enhancement module
│   ├── image_enhancer.py       # Preprocessing pipeline
│   ├── gui.py                  # PyQt5 GUI
│   ├── config.py               # Configuration management
│   └── dict/                   # Bilingual dictionaries
├── scripts/               # Build and export scripts
├── hooks/                 # PyInstaller hooks
├── models/                # ONNX model files (not in repo)
└── requirements.txt       # Python dependencies
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **YOLOv8**: Ultralytics for the efficient object detection model
- **MobileNetV2**: Google Research for the lightweight classification model
- **OpenCV**: For computer vision and DNN backend
- **PyQt5**: For the GUI framework
- **COCO Dataset**: For object class definitions

## 📧 Contact

For questions, issues, or suggestions, please open an issue on GitHub.

---

**Note**: This application processes all data locally. No images or personal information are transmitted over the network. Your privacy is protected.


Developed By Muhammed Murat Yanaşoğlu
MSc. Artificial Intelligence Engineering Student
Near East University
