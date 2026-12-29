"""
归结演绎推理引擎

包含两个实现，用于性能对比：
    1. BaselineProver  —— 朴素“给定子句”饱和归结：无启发式、无剪枝
    2. OptimizedProver —— 集合支持策略 + 最短子句优先 + 包含剪枝 + 重言式剔除
"""
from __future__ import annotations

import heapq
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .fol_logic import Clause, apply_literal, unify_atoms
from .knowledge_base import NamedClause


# --------------------------------------------------------------------------
# 归结操作
# --------------------------------------------------------------------------


def resolve_clauses(c1: Clause, c2: Clause) -> List[Clause]:
    """返回 c1、c2 的全部二元归结式（已剔除重言式）"""
    results: List[Clause] = []
    seen = set()
    for l1 in c1.literals:
        for l2 in c2.literals:
            if l1.negated == l2.negated:      # 极性必须相反
                continue
            if l1.atom.pred != l2.atom.pred:  # 谓词名必须一致
                continue
            subst = unify_atoms(l1.atom, l2.atom)
            if subst is None:
                continue
            lits = set()
            for l in c1.literals:
                if l != l1:
                    lits.add(apply_literal(l, subst))
            for l in c2.literals:
                if l != l2:
                    lits.add(apply_literal(l, subst))
            # 重言式剔除：同时包含 P 与 ~P 的子句恒真，直接丢弃
            if any(l.negate() in lits for l in lits):
                continue
            cl = Clause(frozenset(lits))
            if cl in seen:
                continue
            seen.add(cl)
            results.append(cl)
    return results


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------


@dataclass
class ClauseNode:
    idx: int
    clause: Clause
    label: str = ""
    parents: Tuple[int, ...] = ()
    rule: str = ""

    def __str__(self) -> str:
        return f"[{self.idx}] {self.clause}"


@dataclass
class ProofStats:
    attempts: int = 0          # 尝试归结的子句对数（搜索空间大小）
    generated: int = 0         # 生成的归结式数量
    kept: int = 0              # 实际加入池子的新子句数
    rounds: int = 0            # 轮次（饱和归结层数）
    elapsed: float = 0.0       # 耗时（秒）
    pool_size: int = 0         # 最终子句池大小


@dataclass
class ProofOutcome:
    success: bool
    stats: ProofStats
    nodes: List[ClauseNode]
    empty_idx: Optional[int] = None
    budget_exceeded: bool = False

    # ---- 证明树回溯 ----
    def proof_steps(self) -> List[ClauseNode]:
        if not self.success or self.empty_idx is None:
            return []
        order: List[ClauseNode] = []
        visited = set()

        def rec(i: int) -> None:
            if i in visited:
                return
            visited.add(i)
            node = self.nodes[i]
            for p in node.parents:
                rec(p)
            order.append(node)

        rec(self.empty_idx)
        return order

    def format_proof(self, show_all: bool = True) -> str:
        steps = self.proof_steps()
        if not steps:
            return "（未找到证明）"
        lines = [f"证明成功，共 {len(steps)} 个推理步骤："]
        for k, node in enumerate(steps, 1):
            src = ""
            if node.label:
                src = f"     ← 知识库 {node.label}"
            elif node.parents:
                src = f"     ← 归结 {list(node.parents)}"
            lines.append(f"  Step {k:2d}: {node.clause}{src}")
        return "\n".join(lines)


class _Pool:
    """子句池：去重 + 支持性标记 + 按长度分桶"""

    def __init__(self) -> None:
        self.nodes: List[ClauseNode] = []
        self.index: Dict[Clause, int] = {}
        self.supported: List[bool] = []
        self.by_size: Dict[int, List[int]] = defaultdict(list)

    def add(self, clause: Clause, label: str = "",
            parents: Tuple[int, ...] = (), rule: str = "",
            supported: bool = False) -> Tuple[int, bool]:
        if clause in self.index:
            i = self.index[clause]
            if supported:
                self.supported[i] = True
            return i, False
        idx = len(self.nodes)
        self.nodes.append(ClauseNode(idx, clause, label, parents, rule))
        self.index[clause] = idx
        self.supported.append(supported)
        self.by_size[len(clause)].append(idx)
        return idx, True

    def __len__(self) -> int:
        return len(self.nodes)


def _subsumed_by_pool(pool: _Pool, clause: Clause) -> bool:
    """包含剪枝：若池中已存在子句 C ⊆ clause，则 clause 冗余"""
    n = len(clause)
    for size in range(0, n + 1):
        for idx in pool.by_size.get(size, []):
            if pool.nodes[idx].clause.literals <= clause.literals:
                return True
    return False


# --------------------------------------------------------------------------
# 一、朴素饱和归结（Baseline）
# --------------------------------------------------------------------------


class BaselineProver:
    """
    朴素归结证明器（对照组）：
        - 每一轮把本轮新生成的子句与当前全体子句做两两归结
        - 不使用启发式排序
        - 不做包含剪枝、不做支持集限制
    """

    def __init__(self, kb: List[NamedClause], goal_clause: Clause):
        self.pool = _Pool()
        for nc in kb:
            self.pool.add(nc.clause, nc.name)
        self.goal_idx, _ = self.pool.add(goal_clause, "¬Goal")

    def prove(self, max_attempts: int = 300_000,
              max_rounds: int = 20,
              time_limit: float = 60.0) -> ProofOutcome:
        t0 = time.perf_counter()
        stats = ProofStats()
        frontier = list(range(len(self.pool)))

        while frontier:
            if (time.perf_counter() - t0 > time_limit
                    or stats.attempts > max_attempts
                    or stats.rounds >= max_rounds):
                stats.elapsed = time.perf_counter() - t0
                stats.pool_size = len(self.pool)
                return ProofOutcome(False, stats, self.pool.nodes,
                                    budget_exceeded=True)

            stats.rounds += 1
            pool_size = len(self.pool)
            new_idx: List[int] = []

            for ci in frontier:
                for cj in range(pool_size):
                    if cj == ci:
                        continue
                    stats.attempts += 1
                    if stats.attempts > max_attempts:
                        break
                    for r in resolve_clauses(self.pool.nodes[ci].clause,
                                             self.pool.nodes[cj].clause):
                        stats.generated += 1
                        idx, is_new = self.pool.add(r, parents=(ci, cj))
                        if is_new:
                            stats.kept += 1
                            new_idx.append(idx)
                            if len(r) == 0:
                                stats.elapsed = time.perf_counter() - t0
                                stats.pool_size = len(self.pool)
                                return ProofOutcome(True, stats, self.pool.nodes,
                                                    empty_idx=idx)
                if stats.attempts > max_attempts:
                    break

            frontier = new_idx

        stats.elapsed = time.perf_counter() - t0
        stats.pool_size = len(self.pool)
        return ProofOutcome(False, stats, self.pool.nodes)


# --------------------------------------------------------------------------
# 二、优化归结（集合支持 + 最佳优先 + 剪枝）
# --------------------------------------------------------------------------


class OptimizedProver:
    """
    优化归结证明器：
        1. 集合支持策略（Set-of-Support）：只允许至少一方来源于否定目标的子句参与归结
        2. 最佳优先搜索：按子句长度（短子句优先）用堆排序调度
        3. 包含剪枝：新子句若被池中已有子句包含则丢弃
        4. 重言式剔除（在 resolve_clauses 内完成）
        5. 子句去重
    """

    def __init__(self, kb: List[NamedClause], goal_clause: Clause):
        self.pool = _Pool()
        for nc in kb:
            self.pool.add(nc.clause, nc.name, supported=False)
        self.goal_idx, _ = self.pool.add(goal_clause, "¬Goal", supported=True)

    def prove(self, max_attempts: int = 300_000,
              time_limit: float = 60.0) -> ProofOutcome:
        t0 = time.perf_counter()
        stats = ProofStats()

        # 议程：最小堆，(子句长度, 子句编号)
        agenda: List[Tuple[int, int]] = []
        for node in self.pool.nodes:
            heapq.heappush(agenda, (len(node.clause), node.idx))

        processed = set()

        while agenda:
            if (time.perf_counter() - t0 > time_limit
                    or stats.attempts > max_attempts):
                stats.elapsed = time.perf_counter() - t0
                stats.pool_size = len(self.pool)
                return ProofOutcome(False, stats, self.pool.nodes,
                                    budget_exceeded=True)

            stats.rounds += 1
            _, ci = heapq.heappop(agenda)
            if ci in processed:
                continue
            processed.add(ci)

            pool_size = len(self.pool)
            for cj in range(pool_size):
                if cj == ci:
                    continue
                # —— 集合支持策略 ——
                if not (self.pool.supported[ci] or self.pool.supported[cj]):
                    continue

                stats.attempts += 1
                if stats.attempts > max_attempts:
                    break

                for r in resolve_clauses(self.pool.nodes[ci].clause,
                                         self.pool.nodes[cj].clause):
                    stats.generated += 1
                    if r in self.pool.index:
                        continue
                    # —— 包含剪枝 ——
                    if _subsumed_by_pool(self.pool, r):
                        continue

                    idx, is_new = self.pool.add(r, parents=(ci, cj),
                                                supported=True)
                    if is_new:
                        stats.kept += 1
                        heapq.heappush(agenda, (len(r), idx))
                        if len(r) == 0:
                            stats.elapsed = time.perf_counter() - t0
                            stats.pool_size = len(self.pool)
                            return ProofOutcome(True, stats, self.pool.nodes,
                                                empty_idx=idx)

        stats.elapsed = time.perf_counter() - t0
        stats.pool_size = len(self.pool)
        return ProofOutcome(False, stats, self.pool.nodes)