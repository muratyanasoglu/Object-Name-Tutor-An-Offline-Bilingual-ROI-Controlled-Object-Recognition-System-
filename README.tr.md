# Obje İsim Öğretici

## Genel Bakış
- Günlük nesneleri tespit edip İngilizce ve Türkçe adlarını gösteren/okuyan offline masaüstü uygulaması.
- İnternetsiz Windows dizüstülerde çalışır; modeller ve kaynaklar paketlenir.

## Özellikler
- Çoklu nesne tespiti ve her zaman çift dilli (EN/TR) overlay
- Dil ve TTS ayarı; Otomatik TTS seçeneği
- Webcam ve görüntü dosyası; anlık görüntü ve CSV dışa aktarma
- EN/TR lokalize pop-up mesajları (Bilgi/Uyarı/Hata)
- `%APPDATA%/ObjectNameTutor/config.json` ile ayar kalıcılığı

## Gereksinimler
- Windows, Python 3.10+
- `pip install -r requirements.txt`
- Tam offline tespit için `models/yolov8n.onnx` yerleştirin

## Hızlı Başlangıç
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Paketleme (Windows)
```
pip install pyinstaller
python scripts\build_windows.py
```
Dağıtım için `ObjectNameTutor.exe` (ve modele gömülmediyse `models\yolov8n.onnx`).

## Kullanım
- Araç çubuğu: Open Image, Start/Stop Webcam, Speak, Save Snapshot, Export CSV, Settings
- Ana dil: İngilizce/Türkçe; overlay her zaman EN/TR birlikte
- Güven eşiği ve Auto TTS Ayarlar menüsünden

## Offline ve Mahremiyet
- Veri cihazdan çıkmaz; tüm işleme lokalde
- Türkçe ses yoksa uygulama İngilizce sesle devam eder ve ipucu gösterir

## Kelime Dağarcığını Genişletme
- `object_tutor/dict/coco_en_tr.json` dosyasını düzenleyin
- Opsiyonel CLIP fallback ile COCO ötesi kapsam

## Sorun Giderme
- ONNX model yok: `models/yolov8n.onnx` ekleyin veya modeli gömerek yeniden derleyin
- Webcam meşgul: Kamerayı kullanan uygulamaları kapatıp tekrar deneyin
- Türkçe ses yok: Türkçe SAPI sesi kurun veya İngilizce sesle devam edin

## Daha Fazla
- `docs/architecture.md`, `docs/install.md`, `docs/usage.md`, `docs/packaging.md`, `docs/extending.md`, `docs/troubleshooting.md`


Daha Fazla Bilgi İçin İngilizce README.md dosyasını ziyaret edebilirsiniz.

Muhammed Murat Yanaşoğlu
MSc. Artificial Intelligence Engineering Student
Near East University
