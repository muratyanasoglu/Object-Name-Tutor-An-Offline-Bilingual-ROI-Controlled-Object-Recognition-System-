import os

def resolve_yolo_path():
    here = os.path.dirname(__file__)
    local = os.path.join(here, "..", "models", "yolov8n.pt")
    local = os.path.normpath(local)
    if os.path.exists(local):
        return local
    return "yolov8n.pt"