# C:\Users\LENOVO\Desktop\py4\core.py
import random, torch, torch.nn.functional as F
from collections import defaultdict

# ---------- Episodic 采样 ----------
class EpisodicBatchSampler:
    def __init__(self, labels, n_way, k_shot, q_query, episodes):
        self.cls2idx = defaultdict(list)
        for i, y in enumerate(labels): self.cls2idx[y].append(i)
        self.classes = list(self.cls2idx)
        self.n, self.k, self.q, self.episodes = n_way, k_shot, q_query, episodes
    def __len__(self): return self.episodes
    def __iter__(self):
        for _ in range(self.episodes):
            chosen = random.sample(self.classes, self.n)
            s_idx, q_idx = [], []
            for c in chosen:
                pick = random.sample(self.cls2idx[c], self.k + self.q)
                s_idx += pick[:self.k]; q_idx += pick[self.k:]
            yield s_idx, q_idx

def fetch_episode(dataset, s_idx, q_idx, n_way, k_shot, q_query):
    """一次性取图，生成 remapped 标签（0..N-1）。"""
    imgs = torch.stack([dataset[i][0] for i in s_idx + q_idx])
    ns = len(s_idx)
    s_y = torch.arange(n_way).repeat_interleave(k_shot)
    q_y = torch.arange(n_way).repeat_interleave(q_query)
    return imgs[:ns], s_y, imgs[ns:], q_y

# ---------- 校准器 ----------
class GaussianFeatureCalibrator:
    """
    均值-方差校准（对角高斯）+ 原型自适应收缩。
    base_means/base_vars: (C_base, D)，仅由 base 训练类统计。
    """
    def __init__(self, base_means, base_vars, top_m=5, lam=0.5, beta=0.2):
        self.base_means = base_means
        self.base_means_norm = F.normalize(base_means, dim=1)
        self.base_vars = base_vars
        self.top_m, self.lam, self.beta = top_m, lam, beta
    @torch.no_grad()
    def calibrate(self, support_feats, support_labels, n_way):
        protos = []
        for c in range(n_way):
            f = support_feats[support_labels == c]
            mu_s = f.mean(0)
            var_s = f.var(0, unbiased=False) if f.size(0) > 1 else torch.ones_like(mu_s)
            sim = torch.mm(F.normalize(mu_s.unsqueeze(0), dim=1),
                           self.base_means_norm.t()).squeeze(0)
            sims, idx = sim.topk(min(self.top_m, sim.numel()))
            w = F.softmax(sims, 0)
            mu_b = (self.base_means[idx] * w.unsqueeze(1)).sum(0)
            var_b = (self.base_vars[idx] * w.unsqueeze(1)).sum(0)
            mu_cal = self.lam * mu_s + (1 - self.lam) * mu_b
            _ = self.lam * var_s + (1 - self.lam) * var_b   # 方差仅用于监控
            proto = mu_cal + self.beta * (mu_s - mu_cal)
            protos.append(proto)
        return torch.stack(protos)

def plain_protos(feats, labels, n_way):
    return torch.stack([feats[labels == c].mean(0) for c in range(n_way)])

# ---------- 损失 ----------
def proto_ce_loss(protos, query_feats, query_labels):
    return F.cross_entropy(-torch.cdist(query_feats, protos), query_labels)

def distribution_alignment_loss(protos, base_means, top_m=5):
    sim = torch.mm(F.normalize(protos, dim=1), F.normalize(base_means, dim=1).t())
    idx = sim.topk(min(top_m, sim.size(1)), dim=1).indices
    losses = [F.mse_loss(protos[i], base_means[idx[i]].mean(0))
              for i in range(protos.size(0))]
    return torch.stack(losses).mean()

# ---------- base 统计（仅用 base 训练集） ----------
@torch.no_grad()
def build_base_stats(encoder, loader, device):
    encoder.eval()
    feats, labels = [], []
    for x, y in loader:
        feats.append(encoder(x.to(device)).cpu()); labels.append(y)
    feats, labels = torch.cat(feats), torch.cat(labels)
    means, vars_ = [], []
    for c in labels.unique():
        f = feats[labels == c]
        means.append(f.mean(0)); vars_.append(f.var(0, unbiased=False))
    return torch.stack(means), torch.stack(vars_)