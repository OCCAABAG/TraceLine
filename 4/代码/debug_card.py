import sys
import time
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

print(">>> 1. 开始测试环境...", flush=True)
print(f"PyTorch 版本: {torch.__version__}", flush=True)
print(f"CUDA 是否可用: {torch.cuda.is_available()}", flush=True)

DATA_ROOT = r"C:\Users\LENOVO\Desktop\py4\data\mini_imagenet"

print("\n>>> 2. 正在尝试扫描文件夹 (这里最容易卡死)...", flush=True)
start = time.time()
tf = transforms.Compose([
    transforms.Resize((84, 84)),
    transforms.ToTensor(),
])
# 仅加载 train 看看
train_ds = datasets.ImageFolder(f"{DATA_ROOT}\\train", transform=tf)
print(f"    扫描完成，耗时 {time.time()-start:.2f} 秒，共发现 {len(train_ds.samples)} 张图片。", flush=True)

print("\n>>> 3. 正在测试 DataLoader 取图...", flush=True)
loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
for x, y in loader:
    print(f"    成功取到一个 batch，图片尺寸: {x.shape}，标签: {y}", flush=True)
    break

print("\n>>> 4. 正在测试 ResNet12 模型前向传播...", flush=True)
from models import ResNet12
model = ResNet12()
model.eval()
with torch.no_grad():
    out = model(x)
print(f"    模型成功输出特征，尺寸: {out.shape}", flush=True)

print("\n>>> 测试全部通过！你的基础环境和数据加载没有任何问题。", flush=True)