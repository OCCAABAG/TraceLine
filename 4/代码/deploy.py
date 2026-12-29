# C:\Users\LENOVO\Desktop\py4\deploy.py
import argparse, torch, numpy as np, onnxruntime as ort
from PIL import Image
from torchvision import transforms

CKPT = r"C:\Users\LENOVO\Desktop\py4\resnet12_feature.onnx"

def export_onnx():
    from models import ResNet12
    model = ResNet12().eval()
    dummy = torch.randn(1, 3, 84, 84)
    torch.onnx.export(model, dummy, CKPT,
                      input_names=["image"], output_names=["feature"],
                      opset_version=12, dynamic_axes={"image": {0: "batch"}})
    print(f"exported -> {CKPT}")

class EdgeInfer:
    """端侧：只做特征提取；原型匹配在本地用少量 support 完成。"""
    def __init__(self, onnx_path=CKPT):
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.tf = transforms.Compose([
            transforms.Resize((84, 84)), transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ])
    def extract(self, img_path):
        x = self.tf(Image.open(img_path).convert("RGB")).unsqueeze(0).numpy()
        return self.sess.run(None, {"image": x})[0][0]
    def classify(self, support_paths, query_path, n_way):
        """support_paths: {class_id: [img_path,...]}，返回 query 的预测类。"""
        protos = np.stack([np.mean([self.extract(p) for p in support_paths[c]], 0)
                           for c in range(n_way)])
        q = self.extract(query_path)
        return int(np.linalg.norm(protos - q, axis=1).argmin())

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    if a.export: export_onnx()
    else: print("usage: python deploy.py --export   然后在脚本里调用 EdgeInfer().classify(...)")