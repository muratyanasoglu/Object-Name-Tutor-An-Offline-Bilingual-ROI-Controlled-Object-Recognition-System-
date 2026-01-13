import os
import json
import numpy as np
import cv2

class ClipFallback:
    def __init__(self, dict_path=os.path.join(os.path.dirname(__file__), "dict", "coco_en_tr.json")):
        try:
            import clip
            import torch
            self.clip = clip
            self.torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            with open(dict_path, "r", encoding="utf-8") as f:
                m = json.load(f)
            self.labels_en = list(m.keys())
            self.labels_tr = [m[k] for k in self.labels_en]
            self.text_tokens = clip.tokenize(self.labels_en).to(self.device)
        except Exception:
            self.model = None

    def available(self):
        return self.model is not None

    def classify(self, img_bgr):
        if not self.available():
            return None
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = self.preprocess(self._to_pil(img_rgb)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            image_features = self.model.encode_image(img_pil)
            text_features = self.model.encode_text(self.text_tokens)
            logits = (image_features @ text_features.T).softmax(dim=-1).squeeze(0)
            idx = int(self.torch.argmax(logits).item())
            score = float(logits[idx].item())
        return {"cls_en": self.labels_en[idx], "cls_tr": self.labels_tr[idx], "score": score}

    def _to_pil(self, img_rgb):
        from PIL import Image
        return Image.fromarray(img_rgb)