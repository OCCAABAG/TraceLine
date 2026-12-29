"""
创新点：确定性 + 不确定性混合推理框架（Hybrid Reasoning）

三阶段流水线：
    阶段一（符号层）：一阶逻辑归结演绎 → 输出可解释的硬结论集合
    阶段二（概率层）：贝叶斯网络后验 + D-S 证据融合 → 输出软置信度
    阶段三（融合层）：硬结论约束软置信度，输出带区间的最终判定
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .bayes_network import BayesNet, build_diagnosis_bn
from .ds_theory import (DIAGNOSIS_FRAME, MassFunction, combine_all,
                        conflict_weighted_combine, murphy_average)
from .fol_logic import Clause, negate_goal_text, parse_atom
from .knowledge_base import GOAL_ATOM, NamedClause, build_kb
from .resolution import OptimizedProver, ProofOutcome


QUERIES = ["BearingFault(M1)", "RotorImbalance(M1)", "CriticalFault(M1)"]


@dataclass
class HybridResult:
    symbolic: Dict[str, bool]                       # 逻辑层硬结论
    symbolic_steps: Dict[str, int]                  # 每个结论的证明步数
    bayes: Dict[str, float]                         # 贝叶斯后验 P(h|e)
    ds_belief: Dict[str, Tuple[float, float]]       # D-S 的 (Bel, Pl)
    ds_pignistic: Dict[str, float]                  # D-S 的 BetP
    fused: Dict[str, float]                         # 融合后的综合置信度
    verdict: str                                    # 最终判定
    conflict: float                                 # 证据冲突系数


class HybridReasoner:
    """
    参数
    ----
    kb             : 领域知识库
    bn             : 贝叶斯网络
    sensors        : D-S 证据源
    alpha          : 贝叶斯后验在融合中的权重
    conflict_fix   : 冲突修正方式：'none' | 'murphy' | 'weighted'
    """

    def __init__(self,
                 kb: Optional[List[NamedClause]] = None,
                 bn: Optional[BayesNet] = None,
                 sensors: Optional[Sequence[MassFunction]] = None,
                 alpha: float = 0.5,
                 conflict_fix: str = "weighted"):
        self.kb = kb if kb is not None else build_kb()
        self.bn = bn if bn is not None else build_diagnosis_bn()
        self.sensors = list(sensors) if sensors is not None else None
        self.alpha = alpha
        self.conflict_fix = conflict_fix

    # ---------------- 阶段一：符号推理 ----------------
    def symbolic_layer(self) -> Tuple[Dict[str, bool], Dict[str, int]]:
        conclusions: Dict[str, bool] = {}
        steps: Dict[str, int] = {}
        for q in QUERIES:
            prover = OptimizedProver(self.kb, negate_goal_text(q))
            outcome: ProofOutcome = prover.prove()
            name = q.split("(")[0]
            conclusions[name] = outcome.success
            steps[name] = len(outcome.proof_steps()) if outcome.success else 0
        return conclusions, steps

    # ---------------- 阶段二：不确定性推理 ----------------
    def bayes_layer(self, evidence: Dict[str, bool]) -> Dict[str, float]:
        return {v: self.bn.query(v, evidence)[True] for v in DIAGNOSIS_FRAME}

    def ds_layer(self, sensors: Sequence[MassFunction]
                 ) -> Tuple[Dict[str, Tuple[float, float]],
                            Dict[str, float], float]:
        if self.conflict_fix == "none":
            merged, k = combine_all(sensors)
        elif self.conflict_fix == "murphy":
            merged, k = murphy_average(sensors), 0.0
            # 重新估计冲突
            _, k = combine_all(sensors)
        else:
            merged, _ = conflict_weighted_combine(sensors)
            _, k = combine_all(sensors)
        return merged.singleton_table(), merged.pignistic(), k

    # ---------------- 阶段三：融合 ----------------
    def infer(self, evidence: Dict[str, bool],
              sensors: Optional[Sequence[MassFunction]] = None) -> HybridResult:
        sensors = sensors if sensors is not None else (self.sensors or [])

        sym, sym_steps = self.symbolic_layer()
        bay = self.bayes_layer(evidence)
        bel_pl, betp, conflict = self.ds_layer(sensors)

        # ---- 融合规则 ----
        # p_fused(h) = α·P_bn(h) + (1-α)·BetP_ds(h)
        # 若符号层证明 h 成立，则对 p_fused(h) 施加“硬约束修正”：
        #   p_fused(h) ← max(p_fused(h), 0.5 + 0.5·p_fused(h))
        fused: Dict[str, float] = {}
        for h in DIAGNOSIS_FRAME:
            p = self.alpha * bay[h] + (1 - self.alpha) * betp[h]
            if sym.get(h, False):
                p = max(p, 0.5 + 0.5 * p)
            fused[h] = p

        z = sum(fused.values()) or 1.0
        fused = {k: v / z for k, v in fused.items()}

        best = max(fused, key=fused.get)
        if fused[best] >= 0.75:
            level = "高置信"
        elif fused[best] >= 0.55:
            level = "中等置信"
        else:
            level = "低置信（需补充证据）"
        verdict = f"主导故障模式判定为 [{best}]，综合置信度 {fused[best]:.3f}（{level}）"

        return HybridResult(
            symbolic=sym,
            symbolic_steps=sym_steps,
            bayes=bay,
            ds_belief=bel_pl,
            ds_pignistic=betp,
            fused=fused,
            verdict=verdict,
            conflict=conflict,
        )