"""
离散贝叶斯网络 + 精确枚举推理（Enumeration-Ask）
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


class BayesNet:
    """
    变量一律为二值布尔型；CPT 只需给出 P(X=True | parents)
    """

    def __init__(self) -> None:
        self.order: List[str] = []
        self.parents: Dict[str, Tuple[str, ...]] = {}
        self.cpt: Dict[str, Dict[Tuple[bool, ...], float]] = {}

    # ---- 建模 ----
    def add(self, var: str, parents: Sequence[str] = (),
            cpt: Dict[Tuple[bool, ...], float] | float = None) -> None:
        parents = tuple(parents)
        if not parents and not isinstance(cpt, dict):
            cpt = {(): float(cpt)}
        self.order.append(var)
        self.parents[var] = parents
        self.cpt[var] = cpt

    # ---- 查询 ----
    def p_true(self, var: str, assignment: Dict[str, bool]) -> float:
        key = tuple(assignment[p] for p in self.parents[var])
        return self.cpt[var][key]

    def _prob(self, var: str, value: bool, assignment: Dict[str, bool]) -> float:
        p = self.p_true(var, assignment)
        return p if value else 1.0 - p

    def _enumerate(self, vars_: List[str], assignment: Dict[str, bool]) -> float:
        if not vars_:
            return 1.0
        y = vars_[0]
        rest = vars_[1:]
        if y in assignment:
            return (self._prob(y, assignment[y], assignment)
                    * self._enumerate(rest, assignment))
        total = 0.0
        for v in (True, False):
            a2 = dict(assignment)
            a2[y] = v
            total += self._prob(y, v, assignment) * self._enumerate(rest, a2)
        return total

    def query(self, query_var: str, evidence: Dict[str, bool]) -> Dict[bool, float]:
        """P(query_var | evidence)，返回 {True: p, False: 1-p}"""
        d = {}
        for v in (True, False):
            a = dict(evidence)
            a[query_var] = v
            d[v] = self._enumerate(self.order, a)
        z = d[True] + d[False]
        return {True: d[True] / z, False: d[False] / z}

    def joint(self, assignment: Dict[str, bool]) -> float:
        p = 1.0
        for var in self.order:
            p *= self._prob(var, assignment[var], assignment)
        return p


# --------------------------------------------------------------------------
# 领域贝叶斯网络：与逻辑知识库一一对应
# --------------------------------------------------------------------------


def build_diagnosis_bn() -> BayesNet:
    bn = BayesNet()

    # 根节点（先验）
    bn.add("LowOilPressure", (), 0.30)
    bn.add("Overheat", (), 0.35)
    bn.add("Vibration", (), 0.45)

    # 润滑失效 ← 低油压
    bn.add("LubricationFail", ("LowOilPressure",), {
        (False,): 0.08,
        (True,): 0.85,
    })

    # 轴承磨损 ← 润滑失效, 过热
    bn.add("BearingWear", ("LubricationFail", "Overheat"), {
        (False, False): 0.05,
        (False, True): 0.40,
        (True, False): 0.55,
        (True, True): 0.85,
    })

    # 轴承故障 ← 轴承磨损
    bn.add("BearingFault", ("BearingWear",), {
        (False,): 0.06,
        (True,): 0.90,
    })

    # 转子不平衡 ← 轴承故障, 振动
    bn.add("RotorImbalance", ("BearingFault", "Vibration"), {
        (False, False): 0.05,
        (False, True): 0.30,
        (True, False): 0.45,
        (True, True): 0.88,
    })

    # 严重故障 ← 转子不平衡, 轴承故障
    bn.add("CriticalFault", ("RotorImbalance", "BearingFault"), {
        (False, False): 0.01,
        (False, True): 0.12,
        (True, False): 0.20,
        (True, True): 0.92,
    })

    return bn


# 与逻辑事实一致的证据
BAYES_EVIDENCE = {
    "LowOilPressure": True,
    "Overheat": True,
    "Vibration": True,
}