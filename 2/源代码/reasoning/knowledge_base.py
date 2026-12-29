"""
领域知识库：工业电机 M1 故障诊断（一阶谓词逻辑规则库）

推理目标：证明 CriticalFault(M1)  ——  电机 M1 存在严重故障
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .fol_logic import Clause, parse_clause


@dataclass
class NamedClause:
    """带名字的子句，便于追踪推理路径来源"""
    name: str
    clause: Clause
    kind: str = "rule"        # fact | rule | noise | goal

    def __str__(self) -> str:
        return f"{self.name}: {self.clause}"


# --------------------------------------------------------------------------
# 基础知识库（确定性推理）
# --------------------------------------------------------------------------
BASE_FACTS: List[str] = [
    "Overheat(M1)",          # 观测：电机过热
    "Vibration(M1)",         # 观测：存在异常振动
]

BASE_RULES: List[tuple] = [
    # R1  过热 ∧ 振动  ⇒  轴承磨损
    ("R1", "~Overheat(?x) | ~Vibration(?x) | BearingWear(?x)"),
    # R2  轴承磨损  ⇒  轴承故障
    ("R2", "~BearingWear(?x) | BearingFault(?x)"),
    # R3  轴承故障 ∧ 振动  ⇒  转子不平衡
    ("R3", "~BearingFault(?x) | ~Vibration(?x) | RotorImbalance(?x)"),
    # R4  转子不平衡 ∧ 轴承故障  ⇒  严重故障
    ("R4", "~RotorImbalance(?x) | ~BearingFault(?x) | CriticalFault(?x)"),
    # R5  严重故障  ⇒  需要停机检修
    ("R5", "~CriticalFault(?x) | NeedShutdown(?x)"),
    # ---- 以下为干扰规则（扩大搜索空间，验证剪枝效果） ----
    ("R6", "~Overheat(?x) | Warning(?x)"),
    ("R7", "~Vibration(?x) | Noise(?x)"),
    ("R8", "~Noise(?x) | Alarm(?x)"),
    ("R9", "~Warning(?x) | ~Alarm(?x) | Diagnose(?x)"),
]

GOAL_ATOM = "CriticalFault(M1)"


def build_kb(noise_level: int = 0) -> List[NamedClause]:
    """
    构建知识库。

    noise_level: 注入的无关冗余规则组数量，用于组合爆炸对比实验。
                 每组包含 3 条完全与证明链无关的子句。
    """
    kb: List[NamedClause] = []

    for i, f in enumerate(BASE_FACTS):
        kb.append(NamedClause(f"F{i + 1}", parse_clause(f), "fact"))

    for name, rule in BASE_RULES:
        kb.append(NamedClause(name, parse_clause(rule), "rule"))

    for i in range(noise_level):
        kb.append(NamedClause(f"NF{i}", parse_clause(f"Monitor{i}(M1)"), "noise"))
        kb.append(NamedClause(
            f"NR{i}a", parse_clause(f"~Monitor{i}(?x) | AlarmLv{i}(?x)"), "noise"))
        kb.append(NamedClause(
            f"NR{i}b", parse_clause(f"~AlarmLv{i}(?x) | Logged{i}(?x)"), "noise"))

    return kb


def describe_kb(kb: List[NamedClause]) -> str:
    lines = [f"知识库共 {len(kb)} 条子句："]
    for nc in kb:
        lines.append(f"  [{nc.kind:5s}] {nc.name:5s}  {nc.clause}")
    return "\n".join(lines)