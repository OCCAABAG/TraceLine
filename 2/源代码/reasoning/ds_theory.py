"""
D-S 证据理论（Dempster-Shafer Theory）

包含：
    - 基本概率分配（BPA / Mass Function）
    - Dempster 组合规则
    - 信度函数 Bel / 似然函数 Pl / Pignistic 概率
    - 冲突证据修正：折扣系数法 + Murphy 平均法
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Dict, FrozenSet, Iterable, List, Sequence, Tuple


Frame = FrozenSet[str]


class MassFunction:
    """一个证据源的基本概率分配"""

    def __init__(self, frame: Frame, masses: Dict[frozenset, float]):
        self.frame: Frame = frozenset(frame)
        self.masses: Dict[FrozenSet[str], float] = {}
        for k, v in masses.items():
            fs = frozenset(k)
            if v <= 1e-12:
                continue
            if not fs <= self.frame:
                raise ValueError(f"焦元 {fs} 不属于辨识框架 {self.frame}")
            self.masses[fs] = self.masses.get(fs, 0.0) + float(v)
        s = sum(self.masses.values())
        if abs(s - 1.0) > 1e-6:
            raise ValueError(f"质量函数之和必须为 1，当前为 {s}")

    # ---- 基本函数 ----
    def bel(self, target: Iterable[str]) -> float:
        t = frozenset(target)
        return sum(v for k, v in self.masses.items() if k <= t)

    def pl(self, target: Iterable[str]) -> float:
        t = frozenset(target)
        return sum(v for k, v in self.masses.items() if k & t)

    def pignistic(self) -> Dict[str, float]:
        """Pignistic 概率变换：BetP(x) = Σ_{A∋x} m(A)/|A|"""
        bet = {x: 0.0 for x in self.frame}
        for a, m in self.masses.items():
            for x in a:
                bet[x] += m / len(a)
        return bet

    def singleton_table(self) -> Dict[str, Tuple[float, float]]:
        """返回每个单元素焦元的 (Bel, Pl) 区间"""
        return {x: (self.bel([x]), self.pl([x])) for x in sorted(self.frame)}

    def __str__(self) -> str:
        parts = []
        for k, v in sorted(self.masses.items(), key=lambda kv: -kv[1]):
            name = "Θ" if k == self.frame else "{" + ",".join(sorted(k)) + "}"
            parts.append(f"m({name})={v:.4f}")
        return "  ".join(parts)


# --------------------------------------------------------------------------
# 组合规则
# --------------------------------------------------------------------------


def dempster_combine(m1: MassFunction, m2: MassFunction
                     ) -> Tuple[MassFunction, float]:
    """Dempster 组合规则，返回 (组合后质量函数, 冲突系数 K)"""
    if m1.frame != m2.frame:
        raise ValueError("两个证据的辨识框架必须一致")
    acc: Dict[FrozenSet[str], float] = defaultdict(float)
    conflict = 0.0
    for a, ma in m1.masses.items():
        for b, mb in m2.masses.items():
            inter = a & b
            if not inter:
                conflict += ma * mb
            else:
                acc[inter] += ma * mb
    if conflict > 1.0 - 1e-12:
        raise ValueError("证据完全冲突，Dempster 规则失效")
    norm = 1.0 - conflict
    return MassFunction(m1.frame, {k: v / norm for k, v in acc.items()}), conflict


def combine_all(masses: Sequence[MassFunction]) -> Tuple[MassFunction, float]:
    """依次组合多个证据源，返回 (结果, 累计冲突系数)"""
    if not masses:
        raise ValueError("至少需要一个证据源")
    cur = masses[0]
    total_k = 0.0
    for m in masses[1:]:
        cur, k = dempster_combine(cur, m)
        total_k += k
    return cur, total_k


# --------------------------------------------------------------------------
# 冲突证据修正
# --------------------------------------------------------------------------


def discount(m: MassFunction, reliability: float) -> MassFunction:
    """折扣法：按证据源可靠性 α 衰减"""
    new = {k: v * reliability for k, v in m.masses.items() if k != m.frame}
    new[m.frame] = 1.0 - sum(new.values())
    return MassFunction(m.frame, new)


def murphy_average(masses: Sequence[MassFunction]) -> MassFunction:
    """Murphy 平均法：先对各证据质量取算术平均，再自组合 n-1 次"""
    n = len(masses)
    frame = masses[0].frame
    acc: Dict[FrozenSet[str], float] = defaultdict(float)
    for m in masses:
        for k, v in m.masses.items():
            acc[k] += v / n
    avg = MassFunction(frame, dict(acc))
    cur = avg
    for _ in range(n - 1):
        cur, _ = dempster_combine(cur, avg)
    return cur


def conflict_weighted_combine(masses: Sequence[MassFunction]
                              ) -> Tuple[MassFunction, List[float]]:
    """
    冲突度加权修正组合（本作业改进方案）：
        1. 先两两计算 Jaccard 距离型一致度
        2. 每个证据的支持度 = 与其他证据一致度之和
        3. 归一化得到可靠性权重 α_i，对证据做折扣
        4. 再使用 Dempster 规则合成
    """
    n = len(masses)
    # 计算两两一致度
    agree = [[0.0] * n for _ in range(n)]
    for i in range(n):
        agree[i][i] = 1.0
        for j in range(i + 1, n):
            s = 0.0
            for a, ma in masses[i].masses.items():
                for b, mb in masses[j].masses.items():
                    inter = len(a & b)
                    union = len(a | b)
                    if union:
                        s += ma * mb * (inter / union)
            agree[i][j] = agree[j][i] = s

    support = [sum(agree[i][j] for j in range(n) if j != i) for i in range(n)]
    total = sum(support) or 1.0
    weights = [s / total * (n - 1) for s in support]   # 归一化到均值 1 附近
    weights = [min(1.0, max(0.0, w)) for w in weights]

    discounted = [discount(masses[i], weights[i]) for i in range(n)]
    result, k = combine_all(discounted)
    return result, weights


# --------------------------------------------------------------------------
# 领域证据
# --------------------------------------------------------------------------

DIAGNOSIS_FRAME: Frame = frozenset({"BearingFault", "RotorImbalance", "CriticalFault"})


def build_sensor_evidence() -> List[MassFunction]:
    """三个独立传感器给出的证据源"""
    f = DIAGNOSIS_FRAME

    m1 = MassFunction(f, {                       # 振动频谱分析
        frozenset({"BearingFault", "RotorImbalance"}): 0.55,
        frozenset({"RotorImbalance"}): 0.25,
        f: 0.20,
    })
    m2 = MassFunction(f, {                       # 温度趋势分析
        frozenset({"RotorImbalance", "CriticalFault"}): 0.50,
        frozenset({"CriticalFault"}): 0.30,
        f: 0.20,
    })
    m3 = MassFunction(f, {                       # 油液磨粒分析
        frozenset({"BearingFault"}): 0.70,
        f: 0.30,
    })
    return [m1, m2, m3]


def build_conflict_evidence() -> List[MassFunction]:
    """构造高冲突证据组，用于演示 Zadeh 悖论与修正效果"""
    f = DIAGNOSIS_FRAME
    a = MassFunction(f, {frozenset({"BearingFault"}): 0.98,
                         frozenset({"RotorImbalance"}): 0.01,
                         f: 0.01})
    b = MassFunction(f, {frozenset({"RotorImbalance"}): 0.98,
                         frozenset({"BearingFault"}): 0.01,
                         f: 0.01})
    c = MassFunction(f, {frozenset({"BearingFault"}): 0.98,
                         frozenset({"RotorImbalance"}): 0.01,
                         f: 0.01})
    return [a, b, c]