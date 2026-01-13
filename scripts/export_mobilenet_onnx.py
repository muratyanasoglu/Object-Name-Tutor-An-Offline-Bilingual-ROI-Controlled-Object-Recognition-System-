import json
import torchvision.models as models
import torch

m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
m.eval()
dummy = torch.randn(1,3,224,224)
torch.onnx.export(m, dummy, "mobilenetv2.onnx", opset_version=12, input_names=["input"], output_names=["prob"], dynamic_axes={"input": {0: "batch"}, "prob": {0: "batch"}})

idx = models.MobileNet_V2_Weights.IMAGENET1K_V1.meta["categories"]
class_index = {str(i): ["", idx[i]] for i in range(len(idx))}
with open("object_tutor/dict/imagenet_class_index.json", "w", encoding="utf-8") as f:
    json.dump(class_index, f)