import os
import json
import numpy as np
import cv2

class CV2Classifier:
    def __init__(self, onnx_path=os.path.join(os.path.dirname(__file__), "..", "models", "mobilenetv2.onnx"), index_path=os.path.join(os.path.dirname(__file__), "dict", "imagenet_class_index.json"), dict_path=os.path.join(os.path.dirname(__file__), "dict", "imagenet_en_tr.json")):
        self.onnx_path = os.path.normpath(onnx_path)
        if not os.path.exists(self.onnx_path):
            raise FileNotFoundError(self.onnx_path)
        self.net = cv2.dnn.readNetFromONNX(self.onnx_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        with open(index_path, "r", encoding="utf-8") as f:
            self.class_index = json.load(f)
        with open(dict_path, "r", encoding="utf-8") as f:
            self.map_en_tr = json.load(f)

    def classify(self, img_bgr, topk=5):
        blob = cv2.dnn.blobFromImage(img_bgr, scalefactor=1/255.0, size=(224,224), mean=(0,0,0), swapRB=True, crop=False)
        mean = np.array([0.485, 0.456, 0.406]).reshape(1,3,1,1)
        std = np.array([0.229, 0.224, 0.225]).reshape(1,3,1,1)
        blob = (blob - mean) / std
        self.net.setInput(blob)
        out = self.net.forward()
        logits = out.flatten()
        e = np.exp(logits - np.max(logits))
        probs = e / np.sum(e)
        order = np.argsort(probs)[::-1][:topk]
        results = []
        for idx in order:
            idx = int(idx)
            score = float(probs[idx])
            sid, en = self.class_index.get(str(idx), ["", "unknown"])
            tr = self.map_en_tr.get(en, en)
            results.append({"cls_en": en, "cls_tr": tr, "score": score, "idx": idx, "sid": sid})
        return results