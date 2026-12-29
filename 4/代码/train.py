# C:\Users\LENOVO\Desktop\py4\train.py
import argparse, random, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.func import functional_call
import time
import itertools

from models import ResNet12, fomaml_adapt
from core import (EpisodicBatchSampler, fetch_episode, GaussianFeatureCalibrator,
                  plain_protos, proto_ce_loss, distribution_alignment_loss, build_base_stats)

DATA_ROOT = r"C:\Users\LENOVO\Desktop\py4\data\mini_imagenet"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def make_ds(split, train=True):
    tf = transforms.Compose([
        transforms.Resize((84, 84)),
        transforms.RandomHorizontalFlip() if train else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    return datasets.ImageFolder(f"{DATA_ROOT}\\{split}", transform=tf)

def build_loader(ds, n_way, k, q, episodes):
    labels = [y for _, y in ds.samples]
    return EpisodicBatchSampler(labels, n_way, k, q, episodes)

# ---------- 单 episode 前向 ----------
def episode_step(encoder, calibrator, base_means, gamma, s_x, s_y, q_x, q_y, n_way, k, q, train=True):
    s_f = encoder(s_x); q_f = encoder(q_x)
    protos = (calibrator.calibrate(s_f, s_y, n_way) if calibrator
              else plain_protos(s_f, s_y, n_way))
    loss = proto_ce_loss(protos, q_f, q_y)
    if calibrator is not None and gamma > 0:
        loss = loss + gamma * distribution_alignment_loss(protos, base_means)
    acc = (torch.cdist(q_f, protos).argmin(1) == q_y).float().mean().item()
    return loss, acc

# ---------- 训练循环 ----------
def train_episodic(encoder, sampler, dataset, args, calibrator, base_means, optimizer):
    encoder.train(); tot_l = tot_a = 0.0
    start_time = time.time()
    for i, (s_idx, q_idx) in enumerate(sampler):
        s_x, s_y, q_x, q_y = fetch_episode(dataset, s_idx, q_idx, args.n_way, args.k, args.q)
        s_x, s_y, q_x, q_y = s_x.to(DEVICE), s_y.to(DEVICE), q_x.to(DEVICE), q_y.to(DEVICE)
        loss, acc = episode_step(encoder, calibrator, base_means, args.gamma,
                                 s_x, s_y, q_x, q_y, args.n_way, args.k, args.q)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        tot_l += loss.item(); tot_a += acc
        
        if (i + 1) % 10 == 0 or (i + 1) == len(sampler):
            print(f"  [Train] Episode {i+1}/{len(sampler)} | loss: {loss.item():.4f} | acc: {acc:.4f} | {time.time()-start_time:.1f}s", flush=True)
            
    n = len(sampler)
    return tot_l / n, tot_a / n

def train_maml(encoder, sampler, dataset, args, optimizer):
    encoder.eval()
    tot_l = tot_a = 0.0
    for i, (s_idx, q_idx) in enumerate(sampler):
        s_x, s_y, q_x, q_y = fetch_episode(dataset, s_idx, q_idx, args.n_way, args.k, args.q)
        s_x, s_y, q_x, q_y = s_x.to(DEVICE), s_y.to(DEVICE), q_x.to(DEVICE), q_y.to(DEVICE)
        fast = fomaml_adapt(encoder, s_x, s_y, args.n_way, args.k, args.inner_lr, args.inner_steps)
        q_f = functional_call(encoder, fast, (q_x,))
        s_f = functional_call(encoder, fast, (s_x,))
        protos = s_f.view(args.n_way, args.k, -1).mean(1)
        loss = proto_ce_loss(protos, q_f, q_y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        tot_l += loss.item(); tot_a += (torch.cdist(q_f, protos).argmin(1) == q_y).float().mean().item()
        if (i + 1) % 10 == 0 or (i + 1) == len(sampler):
            print(f"  [MAML Train] Episode {i+1}/{len(sampler)} | loss: {loss.item():.4f}", flush=True)
    n = len(sampler)
    return tot_l / n, tot_a / n

# ---------- 评估 ----------
@torch.no_grad()
def evaluate(encoder, sampler, dataset, args, calibrator, base_means):
    encoder.eval(); accs = []
    print(f"  [Eval] 正在测试 {len(sampler)} 个 episodes...", flush=True)
    for i, (s_idx, q_idx) in enumerate(sampler):
        s_x, s_y, q_x, q_y = fetch_episode(dataset, s_idx, q_idx, args.n_way, args.k, args.q)
        s_x, s_y, q_x, q_y = s_x.to(DEVICE), s_y.to(DEVICE), q_x.to(DEVICE), q_y.to(DEVICE)
        _, acc = episode_step(encoder, calibrator, base_means, 0.0,
                              s_x, s_y, q_x, q_y, args.n_way, args.k, args.q, train=False)
        accs.append(acc)
        if (i + 1) % 25 == 0 or (i + 1) == len(sampler):
            print(f"    [Eval] 进度 {i+1}/{len(sampler)} | 当前平均准确率: {sum(accs)/len(accs):.4f}", flush=True)
    return sum(accs) / len(accs)

# ---------- 主流程 ----------
def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed)
    print(f"\n[{args.method.upper()}] 初始化...", flush=True)
    
    train_ds = make_ds("train", True); test_ds = make_ds("test", False)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)

    encoder = ResNet12().to(DEVICE)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)

    # ================= 加入极速预训练，打破 25% 的魔咒 =================
    print("  [加速] 正在对网络进行快速预训练，提取真实特征...", flush=True)
    encoder.train()
    pre_cls = torch.nn.Linear(512, len(train_ds.classes)).to(DEVICE)
    opt_pre = torch.optim.SGD(list(encoder.parameters()) + list(pre_cls.parameters()), lr=0.1, momentum=0.9)
    for x, y in itertools.islice(train_loader, 5):
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt_pre.zero_grad()
        loss_pre = torch.nn.functional.cross_entropy(pre_cls(encoder(x)), y)
        loss_pre.backward()
        opt_pre.step()
    print("  [加速] 预训练完成！", flush=True)
    # =================================================================

    base_means = base_vars = None
    calibrator = None
    if args.method == "calibrated":
        print("  正在提取 base 特征统计量 (前 10 个 batch)...", flush=True)
        short_loader = itertools.islice(train_loader, 10)
        base_means, base_vars = build_base_stats(encoder, short_loader, DEVICE)
        base_means, base_vars = base_means.to(DEVICE), base_vars.to(DEVICE)
        calibrator = GaussianFeatureCalibrator(base_means, base_vars,
                                              top_m=args.top_m, lam=args.lam, beta=args.beta)

    sampler = build_loader(train_ds, args.n_way, args.k, args.q, args.episodes_per_epoch)
    test_sampler = build_loader(test_ds, args.n_way, args.k, args.q, args.eval_episodes)

    for ep in range(args.epochs):
        print(f"\nEpoch {ep+1}/{args.epochs} 开始...", flush=True)
        if args.method == "maml":
            tl, ta = train_maml(encoder, sampler, train_ds, args, optimizer)
        else:
            tl, ta = train_episodic(encoder, sampler, train_ds, args, calibrator, base_means, optimizer)
        print(f"Epoch {ep+1} 结束 | loss={tl:.4f} train_acc={ta:.4f}", flush=True)

    if args.method == "calibrated": 
        print("  正在更新校准用的 base 统计量...", flush=True)
        short_loader = itertools.islice(train_loader, 10)
        base_means, base_vars = build_base_stats(encoder, short_loader, DEVICE)
        base_means = base_means.to(DEVICE)

    print("\n开始最终测试...", flush=True)
    test_acc = evaluate(encoder, test_sampler, test_ds, args, calibrator, base_means)
    print(f"\n[{args.method}] 完成！ {args.n_way}w{args.k}s{args.q}q test_acc={test_acc:.4f}\n", flush=True)
    return test_acc

# ---------- 消融 ----------
ABLATIONS = [
    ("A0 baseline",            dict(method="baseline")),
    ("A1 calib only",          dict(method="calibrated", lam=0.5, beta=0.0, gamma=0.0)),
    ("A2 calib+adapt",         dict(method="calibrated", lam=0.5, beta=0.2, gamma=0.0)),
    ("A3 full (calib+adapt+reg)", dict(method="calibrated", lam=0.5, beta=0.2, gamma=0.05)),
    ("A4 reg too strong",      dict(method="calibrated", lam=0.5, beta=0.2, gamma=0.2)),
    ("A5 adapt too strong",    dict(method="calibrated", lam=0.5, beta=0.5, gamma=0.05)),
]

def run_ablation(args):
    print(f"{'config':30s}  test_acc", flush=True)
    for name, over in ABLATIONS:
        cfg = vars(args).copy(); cfg.update(over)
        ns = argparse.Namespace(**cfg)
        acc = run(ns)
        print(f"{name:30s}  {acc:.4f}", flush=True)

# ---------- CLI ----------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["baseline", "maml", "calibrated"], default="calibrated")
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--epochs", type=int, default=1) 
    p.add_argument("--episodes_per_epoch", type=int, default=10)
    p.add_argument("--eval_episodes", type=int, default=20)
    
    p.add_argument("--n_way", type=int, default=5)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--q", type=int, default=15)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.05)
    p.add_argument("--top_m", type=int, default=5)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.2)
    p.add_argument("--inner_lr", type=float, default=0.01)
    p.add_argument("--inner_steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.ablation:
        run_ablation(args)
    else:
        run(args)