# C:\Users\LENOVO\Desktop\py4\models.py
import torch, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call

class BasicBlock(nn.Module):
    def __init__(self, in_p, p, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_p, p, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(p)
        self.conv2 = nn.Conv2d(p, p, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(p)
        self.short = nn.Sequential()
        if stride != 1 or in_p != p:
            self.short = nn.Sequential(
                nn.Conv2d(in_p, p, 1, stride, bias=False), nn.BatchNorm2d(p))
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out)) + self.short(x)
        return F.relu(out)

class ResNet12(nn.Module):
    """4 stage × 1 block，通道 64→128→256→512，输出 512 维特征。"""
    def __init__(self, feat_dim=512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True))
        self.l1 = self._blk(64, 64, 1)
        self.l2 = self._blk(64, 128, 2)
        self.l3 = self._blk(128, 256, 2)
        self.l4 = self._blk(256, 512, 2)
        self.fc = nn.Linear(512, feat_dim, bias=False)
        self.in_p = 64
    def _blk(self, in_p, p, s):
        layer = BasicBlock(in_p, p, s); self.in_p = p
        return layer
    def forward(self, x):
        x = self.stem(x); x = self.l1(x); x = self.l2(x); x = self.l3(x); x = self.l4(x)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))

def fomaml_adapt(encoder, support_x, support_labels, n_way, k_shot, inner_lr=0.01, inner_steps=1):
    """FOMAML inner loop：返回 fast_weights（一阶近似，不做二阶图）。"""
    fast = {n: p for n, p in encoder.named_parameters()}
    for _ in range(inner_steps):
        feats = functional_call(encoder, fast, (support_x,))
        protos = feats.view(n_way, k_shot, -1).mean(1)
        loss = F.cross_entropy(-torch.cdist(feats, protos), support_labels)
        grads = torch.autograd.grad(loss, list(fast.values()))
        fast = {n: p - inner_lr * g for (n, p), g in zip(fast.items(), grads)}
    return fast