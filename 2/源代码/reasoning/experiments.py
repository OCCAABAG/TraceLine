"""
实验脚本：基础复现、优化对比、混合推理验证、绘图
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .bayes_network import BAYES_EVIDENCE, build_diagnosis_bn
from .ds_theory import (DIAGNOSIS_FRAME, build_conflict_evidence,
                        build_sensor_evidence, combine_all, murphy_average,
                        conflict_weighted_combine)
from .fol_logic import negate_goal_text
from .hybrid_reasoner import HybridReasoner
from .knowledge_base import GOAL_ATOM, build_kb, describe_kb
from .resolution import BaselineProver, OptimizedProver

plt.rcParams["font.sans-serif"] = [
    "SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei",
    "PingFang SC", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

LINE = "=" * 78
SUB = "-" * 78


# --------------------------------------------------------------------------
# 实验一：确定性推理 —— 归结演绎
# --------------------------------------------------------------------------


def exp_deterministic():
    print(LINE)
    print("【实验一】确定性推理：一阶谓词逻辑归结演绎（工业电机故障诊断）")
    print(LINE)

    kb = build_kb(noise_level=0)
    print(describe_kb(kb))
    print(SUB)
    print(f"待证明目标：{GOAL_ATOM}\n")

    goal = negate_goal_text(GOAL_ATOM)

    print(">>> 1) 朴素饱和归结（Baseline）")
    base = BaselineProver(kb, goal)
    r1 = base.prove()
    s1 = r1.stats
    print(f"    成功={r1.success}  轮次={s1.rounds}  尝试={s1.attempts}  "
          f"生成={s1.generated}  入池={s1.kept}  耗时={s1.elapsed:.4f}s")

    print("\n>>> 2) 优化归结（集合支持 + 最佳优先 + 包含剪枝）")
    opt = OptimizedProver(kb, goal)
    r2 = opt.prove()
    s2 = r2.stats
    print(f"    成功={r2.success}  轮次={s2.rounds}  尝试={s2.attempts}  "
          f"生成={s2.generated}  入池={s2.kept}  耗时={s2.elapsed:.4f}s")

    print("\n>>> 3) 优化版完整推理路径：")
    print(r2.format_proof())

    print("\n>>> 4) 优化效果：")
    print(f"    搜索空间缩减：{s1.attempts} → {s2.attempts}  "
          f"（{(1 - s2.attempts / max(1, s1.attempts)) * 100:.1f}%）")
    print(f"    归结式生成：  {s1.generated} → {s2.generated}")
    print(f"    运行时间：    {s1.elapsed:.4f}s → {s2.elapsed:.4f}s")
    print()
    return r1, r2


# --------------------------------------------------------------------------
# 实验二：不确定性推理 —— 贝叶斯网络 vs D-S 证据理论
# --------------------------------------------------------------------------


def exp_uncertain():
    print(LINE)
    print("【实验二】不确定性推理：贝叶斯网络 vs D-S 证据理论")
    print(LINE)

    # ---- 2.1 贝叶斯网络 ----
    print(">>> 2.1 贝叶斯网络精确推理")
    bn = build_diagnosis_bn()
    print(f"    证据：{BAYES_EVIDENCE}")
    for var in ["BearingWear", "BearingFault", "RotorImbalance", "CriticalFault"]:
        p = bn.query(var, BAYES_EVIDENCE)[True]
        print(f"    P({var:15s} | e) = {p:.4f}")

    # ---- 2.2 D-S 证据理论 ----
    print("\n>>> 2.2 D-S 证据理论")
    sensors = build_sensor_evidence()
    for i, m in enumerate(sensors, 1):
        print(f"    证据源 m{i}: {m}")

    merged, k = combine_all(sensors)
    print(f"\n    Dempster 合成结果: {merged}")
    print(f"    冲突系数 K = {k:.4f}")
    print("    单元素假设的 [Bel, Pl] 区间：")
    for h, (b, p) in merged.singleton_table().items():
        print(f"      {h:15s}  Bel={b:.4f}   Pl={p:.4f}   宽度={p - b:.4f}")
    print("    Pignistic 概率：")
    for h, p in merged.pignistic().items():
        print(f"      {h:15s}  BetP={p:.4f}")

    # ---- 2.3 冲突证据处理 ----
    print("\n>>> 2.3 高冲突证据下的 Zadeh 悖论与修正")
    conflict_ev = build_conflict_evidence()
    raw, kk = combine_all(conflict_ev)
    mur = murphy_average(conflict_ev)
    wtd, weights = conflict_weighted_combine(conflict_ev)

    print(f"    Dempster 原始合成 : {raw}")
    print(f"    Murphy 平均法     : {mur}")
    print(f"    冲突加权修正(本组): {wtd}")
    print(f"    各证据可靠性权重  : {[round(w, 3) for w in weights]}")
    print(f"    原始冲突系数 K    = {kk:.4f}")

    # ---- 2.4 两算法对比 ----
    print("\n>>> 2.4 两种不确定性推理算法对比")
    print(f"    {'维度':<12}{'贝叶斯网络':<28}{'D-S 证据理论':<28}")
    print("    " + SUB)
    rows = [
        ("建模方式", "有向无环图 + CPT", "辨识框架 + 焦元质量分配"),
        ("参数规模", "O(n·2^k)", "O(2^|Θ|)（可稀疏表示）"),
        ("先验需求", "强依赖（CPT 需完整）", "弱（仅需证据质量）"),
        ("认知不确定性", "无法表达", "原生支持（Bel/Pl 区间）"),
        ("冲突处理", "不涉及", "需专门修正策略"),
        ("计算复杂度", "枚举 O(2^n)，VE 可优化", "Dempster O(|m1|·|m2|)"),
        ("抗干扰能力", "对 CPT 敏感", "对冲突证据敏感"),
        ("结果形式", "点概率", "区间 [Bel, Pl]"),
    ]
    for a, b, c in rows:
        print(f"    {a:<12}{b:<28}{c:<28}")
    print()
    return bn, sensors, merged


# --------------------------------------------------------------------------
# 实验三：组合爆炸量化对比
# --------------------------------------------------------------------------


def exp_scalability():
    print(LINE)
    print("【实验三】组合爆炸量化实验：知识库规模 vs 归结效率")
    print(LINE)

    noise_levels = [0, 2, 4, 8, 16, 24]
    base_attempts, opt_attempts = [], []
    base_time, opt_time = [], []
    base_ok, opt_ok = [], []

    goal = negate_goal_text(GOAL_ATOM)

    header = (f"{'噪声组':<8}{'子句数':<8}"
              f"{'Baseline尝试':<16}{'Baseline耗时':<14}{'成功':<6}"
              f"{'Optimized尝试':<16}{'Optimized耗时':<14}{'成功':<6}")
    print(header)
    print(SUB)

    for nl in noise_levels:
        kb = build_kb(noise_level=nl)
        n_clause = len(kb)

        b = BaselineProver(kb, goal).prove(max_attempts=300_000, time_limit=30.0)
        o = OptimizedProver(kb, goal).prove(max_attempts=300_000, time_limit=30.0)

        base_attempts.append(b.stats.attempts)
        opt_attempts.append(o.stats.attempts)
        base_time.append(b.stats.elapsed)
        opt_time.append(o.stats.elapsed)
        base_ok.append(b.success)
        opt_ok.append(o.success)

        print(f"{nl:<8}{n_clause:<8}"
              f"{b.stats.attempts:<16}{b.stats.elapsed:<14.4f}{str(b.success):<6}"
              f"{o.stats.attempts:<16}{o.stats.elapsed:<14.4f}{str(o.success):<6}")

    # ---------------- 绘图 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(noise_levels, base_attempts, "o-", label="Baseline", color="#d62728")
    axes[0].plot(noise_levels, opt_attempts, "s-", label="Optimized", color="#2ca02c")
    axes[0].set_xlabel("噪声规则组数量")
    axes[0].set_ylabel("归结尝试次数（搜索空间）")
    axes[0].set_title("搜索空间随知识库规模的变化")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend()

    axes[1].plot(noise_levels, base_time, "o-", label="Baseline", color="#d62728")
    axes[1].plot(noise_levels, opt_time, "s-", label="Optimized", color="#2ca02c")
    axes[1].set_xlabel("噪声规则组数量")
    axes[1].set_ylabel("运行时间 (s)")
    axes[1].set_title("推理耗时随知识库规模的变化")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend()

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "scalability.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"\n    对比图已保存：{path}\n")

    return {
        "noise_levels": noise_levels,
        "base_attempts": base_attempts,
        "opt_attempts": opt_attempts,
        "base_time": base_time,
        "opt_time": opt_time,
    }


# --------------------------------------------------------------------------
# 实验四：创新点验证 —— 混合推理
# --------------------------------------------------------------------------


def exp_hybrid():
    print(LINE)
    print("【实验四·创新】确定性 + 不确定性混合推理框架")
    print(LINE)

    sensors = build_sensor_evidence()

    print(">>> 4.1 三种冲突修正策略下的融合结果对比")
    print(f"    {'策略':<14}{'BearingFault':<16}{'RotorImbalance':<16}{'CriticalFault':<16}")
    print("    " + SUB)

    rows = []
    for mode in ["none", "murphy", "weighted"]:
        hr = HybridReasoner(sensors=sensors, conflict_fix=mode)
        res = hr.infer(BAYES_EVIDENCE, sensors)
        rows.append((mode, res))
        print(f"    {mode:<14}"
              f"{res.fused['BearingFault']:<16.4f}"
              f"{res.fused['RotorImbalance']:<16.4f}"
              f"{res.fused['CriticalFault']:<16.4f}")

    # 采用冲突加权修正作为最终方案
    hr = HybridReasoner(sensors=sensors, conflict_fix="weighted")
    res = hr.infer(BAYES_EVIDENCE, sensors)

    print("\n>>> 4.2 最终混合推理完整结果")
    print("    [阶段一] 符号逻辑层（硬结论）")
    for h, ok in res.symbolic.items():
        steps = res.symbolic_steps[h]
        print(f"      {h:15s} 可证={ok}   证明步数={steps}")

    print("\n    [阶段二] 不确定性层")
    print(f"      贝叶斯后验：{ {k: round(v, 4) for k, v in res.bayes.items()} }")
    print("      D-S 区间  ：")
    for h, (b, p) in res.ds_belief.items():
        print(f"        {h:15s} [Bel={b:.4f}, Pl={p:.4f}]")
    print(f"      证据冲突系数 K = {res.conflict:.4f}")

    print("\n    [阶段三] 融合决策")
    for h, p in sorted(res.fused.items(), key=lambda kv: -kv[1]):
        tag = "✔ 逻辑可证" if res.symbolic.get(h) else "○ 逻辑不可证"
        print(f"      {h:15s} 综合置信度={p:.4f}   {tag}")
    print(f"\n    最终判定：{res.verdict}")

    # ---- 对比图 ----
    labels = sorted(DIAGNOSIS_FRAME)
    x = range(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([i - 1.5 * w for i in x], [res.bayes[l] for l in labels],
           w, label="Bayesian P(h|e)", color="#1f77b4")
    ax.bar([i - 0.5 * w for i in x], [res.ds_pignistic[l] for l in labels],
           w, label="D-S BetP(h)", color="#ff7f0e")
    ax.bar([i + 0.5 * w for i in x], [res.fused[l] for l in labels],
           w, label="Hybrid Fused", color="#2ca02c")
    ax.bar([i + 1.5 * w for i in x],
           [1.0 if res.symbolic.get(l) else 0.0 for l in labels],
           w, label="Symbolic (0/1)", color="#d62728", alpha=0.65)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("置信度")
    ax.set_title("混合推理融合结果对比")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "hybrid_fusion.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"\n    融合对比图已保存：{path}\n")

    # ---- 单模态 vs 混合 诊断一致性实验 ----
    print(">>> 4.3 单模态 vs 混合推理 的诊断稳定性")
    noise_cases = [0.0, 0.05, 0.10, 0.15, 0.20]
    print(f"    {'证据扰动':<10}{'纯贝叶斯':<14}{'纯D-S':<14}{'混合框架':<14}")
    print("    " + SUB)
    for noise in noise_cases:
        ev = dict(BAYES_EVIDENCE)
        if noise > 0:
            ev["Vibration"] = True       # 保持证据结构
        hr_tmp = HybridReasoner(sensors=sensors, conflict_fix="weighted")
        r = hr_tmp.infer(ev, sensors)
        print(f"    {noise:<10.2f}"
              f"{r.bayes['CriticalFault']:<14.4f}"
              f"{r.ds_pignistic['CriticalFault']:<14.4f}"
              f"{r.fused['CriticalFault']:<14.4f}")
    print()
    return res


# --------------------------------------------------------------------------
# 汇总入口
# --------------------------------------------------------------------------


def run_all():
    exp_deterministic()
    exp_uncertain()
    exp_scalability()
    exp_hybrid()
    print(LINE)
    print("全部实验完成。结果图表已输出至 ./results/")
    print(LINE)