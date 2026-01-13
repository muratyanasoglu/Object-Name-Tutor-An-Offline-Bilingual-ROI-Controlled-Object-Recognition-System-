import os
import json
import numpy as np
import cv2

# Original COCO 80 classes in order (model outputs indices 0-79)
COCO_NAMES_80 = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog",
    "horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella",
    "handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat",
    "baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork",
    "knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog",
    "pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv",
    "laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]

def letterbox(img, new_shape=(640,640), color=(114,114,114)):
    h, w = img.shape[:2]
    r = min(new_shape[0]/h, new_shape[1]/w)
    nh, nw = int(round(h*r)), int(round(w*r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (new_shape[0]-nh)//2
    bottom = new_shape[0]-nh-top
    left = (new_shape[1]-nw)//2
    right = new_shape[1]-nw-left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (left, top)

def iou_box(b, B):
    x1 = np.maximum(b[0], B[:,0])
    y1 = np.maximum(b[1], B[:,1])
    x2 = np.minimum(b[2], B[:,2])
    y2 = np.minimum(b[3], B[:,3])
    inter = np.maximum(0, x2-x1) * np.maximum(0, y2-y1)
    ab = (b[2]-b[0])*(b[3]-b[1])
    AB = (B[:,2]-B[:,0])*(B[:,3]-B[:,1])
    union = ab + AB - inter
    return inter / (union + 1e-6)

def nms(boxes, scores, iou=0.45):
    idxs = scores.argsort()[::-1]
    keep = []
    while idxs.size > 0:
        i = idxs[0]
        keep.append(i)
        if idxs.size == 1:
            break
        ious = iou_box(boxes[i], boxes[idxs[1:]])
        idxs = idxs[1:][ious < iou]
    return np.array(keep, dtype=int)

class CV2Detector:
    def __init__(self, onnx_path=os.path.join(os.path.dirname(__file__), "..", "models", "yolov8n.onnx"), dict_path=os.path.join(os.path.dirname(__file__), "dict", "coco_en_tr.json"), conf=0.25, iou=0.45, input_size=(640,640), focus_center_weight=0.5, person_penalty=0.6):
        self.onnx_path = os.path.normpath(onnx_path)
        if not os.path.exists(self.onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        self.net = cv2.dnn.readNetFromONNX(self.onnx_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        with open(dict_path, "r", encoding="utf-8") as f:
            self.map_en_tr = json.load(f)
        self.names = COCO_NAMES_80  # Use full 80 classes for correct index mapping
        # Allowed classes: only those in dictionary
        self.allowed_classes = set(self.map_en_tr.keys())
        self.conf = conf
        self.iou = max(0.35, iou)  # Lower IOU (0.35-0.45) for better detection rate
        self.input_size = input_size
        self.focus_center_weight = focus_center_weight
        self.person_penalty = person_penalty

    def detect(self, img_bgr):
        img, r, (dx, dy) = letterbox(img_bgr, self.input_size)
        blob = cv2.dnn.blobFromImage(img, scalefactor=1.0/255.0, size=self.input_size, mean=(0,0,0), swapRB=True, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()
        # out shape typically (1, 84, 8400) or (1, 8400, 84)
        if out.ndim == 3:
            if out.shape[1] == 84:
                out = np.transpose(out, (0,2,1))
        preds = out[0]  # [num, 84]
        boxes = preds[:, :4]
        scores = preds[:, 4:]
        cls_idx = scores.argmax(axis=1)
        cls_score = scores.max(axis=1)
        mask = cls_score >= self.conf
        boxes = boxes[mask]
        cls_idx = cls_idx[mask]
        cls_score = cls_score[mask]
        if boxes.size == 0:
            return []
        # Convert cx,cy,w,h to xyxy
        cx, cy, w, h = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
        x1 = cx - w/2
        y1 = cy - h/2
        x2 = cx + w/2
        y2 = cy + h/2
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        # map back to original image coords
        boxes_xyxy[:, [0,2]] -= dx
        boxes_xyxy[:, [1,3]] -= dy
        boxes_xyxy /= r
        # NMS - use slightly lower IOU for better detection rate
        nms_iou = max(0.35, min(0.50, self.iou))  # Range: 0.35-0.50 for better detection
        keep = nms(boxes_xyxy, cls_score, iou=nms_iou)
        boxes_xyxy = boxes_xyxy[keep]
        cls_idx = cls_idx[keep]
        cls_score = cls_score[keep]
        h0, w0 = img_bgr.shape[:2]
        cx0, cy0 = w0/2.0, h0/2.0
        res = []
        for box, ci, sc in zip(boxes_xyxy, cls_idx, cls_score):
            if int(ci) >= len(self.names):
                continue  # Skip invalid class indices
            en = self.names[int(ci)]
            # Filter: only include classes in our dictionary (50 classes)
            if en not in self.allowed_classes:
                continue
            tr = self.map_en_tr.get(en, en)
            x1, y1, x2, y2 = [int(max(0, v)) for v in box]
            # focus weighting: prioritize center and larger boxes
            bx = (x1 + x2) / 2.0
            by = (y1 + y2) / 2.0
            dist = np.hypot((bx - cx0) / w0, (by - cy0) / h0)
            area = max(1.0, (x2 - x1) * (y2 - y1)) / (w0 * h0)
            focus_gain = (1.0 - dist) * self.focus_center_weight + area * (1.0 - self.focus_center_weight)
            penalty = self.person_penalty if en == "person" else 1.0
            adj_score = float(sc) * focus_gain * penalty
            res.append({"bbox": (x1, y1, x2, y2), "cls_en": en, "cls_tr": tr, "score": float(sc), "adj_score": adj_score})
        # sort by adjusted score desc
        res.sort(key=lambda d: d.get("adj_score", d["score"]), reverse=True)
        return res

def draw_bilingual(img_bgr, dets, primary="en"):
    from .utils import turkish_to_ascii
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cls_en = d['cls_en']
        cls_tr_ascii = turkish_to_ascii(d['cls_tr'])
        label = f"{cls_en} / {cls_tr_ascii}" if primary == "en" else f"{cls_tr_ascii} / {cls_en}"
        cv2.putText(img_bgr, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    return img_bgr
