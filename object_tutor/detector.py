import os
import json
import cv2
import numpy as np
from .models import resolve_yolo_path

class Detector:
    def __init__(self, model_path=None, dict_path=os.path.join(os.path.dirname(__file__), "dict", "coco_en_tr.json"), conf=0.25, iou=0.45, device=None):
        from ultralytics import YOLO
        model_path = model_path or resolve_yolo_path()
        self.model = YOLO(model_path)
        with open(dict_path, "r", encoding="utf-8") as f:
            self.map_en_tr = json.load(f)
        self.conf = conf
        self.iou = iou
        self.device = device

    def detect(self, img_bgr):
        r = self.model.predict(img_bgr, conf=self.conf, iou=self.iou, device=self.device, verbose=False)
        out = []
        for b in r:
            names = b.names
            for bxyxy, cls, score in zip(b.boxes.xyxy.cpu().numpy(), b.boxes.cls.cpu().numpy(), b.boxes.conf.cpu().numpy()):
                en = names[int(cls)]
                # Filter: only include classes in our dictionary (50 classes)
                if en not in self.map_en_tr:
                    continue
                tr = self.map_en_tr.get(en, en)
                x1, y1, x2, y2 = [int(v) for v in bxyxy]
                out.append({"bbox": (x1, y1, x2, y2), "cls_en": en, "cls_tr": tr, "score": float(score)})
        return out

def draw_bilingual(img_bgr, dets, primary="en"):
    from .utils import turkish_to_ascii
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cls_en = d['cls_en']
        cls_tr_ascii = turkish_to_ascii(d['cls_tr'])
        if primary == "en":
            label = f"{cls_en} / {cls_tr_ascii}"
        else:
            label = f"{cls_tr_ascii} / {cls_en}"
        s = max(0.5, min(1.0, (x2 - x1) * (y2 - y1) / (img_bgr.shape[0] * img_bgr.shape[1])))
        t = max(0.5, min(1.0, s))
        cv2.putText(img_bgr, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, t, (0, 255, 0), 2, cv2.LINE_AA)
    return img_bgr