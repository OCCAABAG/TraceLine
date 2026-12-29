"""
一阶谓词逻辑（First-Order Logic）基础语法对象与合一（Unification）算法。

支持：
    - 项（Term）：常量、变量（以 ? 开头）、函数复合项
    - 原子公式（Atom）：谓词(项, ...)
    - 文字（Literal）：原子公式或其否定
    - 子句（Clause）：文字的析取（用 | 分隔），内部以 frozenset 存储
    - 字符串解析：parse_clause("~Overheat(?x) | BearingWear(?x)")
    - Robinson 合一算法（含 occurs check）
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple

# --------------------------------------------------------------------------
# 一、语法对象
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Term:
    """项：常量 / 变量 / 函数项"""
    name: str
    args: Tuple["Term", ...] = ()

    @property
    def is_var(self) -> bool:
        return self.name.startswith("?")

    @property
    def is_const(self) -> bool:
        return (not self.args) and (not self.is_var)

    def __str__(self) -> str:
        if self.args:
            return f"{self.name}({', '.join(str(a) for a in self.args)})"
        return self.name

    __repr__ = __str__


def Var(name: str) -> Term:
    return Term(name if name.startswith("?") else "?" + name)


def Const(name: str) -> Term:
    return Term(name)


def Func(name: str, *args: Term) -> Term:
    return Term(name, tuple(args))


@dataclass(frozen=True)
class Atom:
    """原子公式：Predicate(t1, ..., tn)"""
    pred: str
    args: Tuple[Term, ...] = ()

    def __str__(self) -> str:
        if self.args:
            return f"{self.pred}({', '.join(str(a) for a in self.args)})"
        return self.pred

    __repr__ = __str__


@dataclass(frozen=True)
class Literal:
    """文字：原子公式 或其否定"""
    atom: Atom
    negated: bool = False

    def negate(self) -> "Literal":
        return Literal(self.atom, not self.negated)

    def __str__(self) -> str:
        return ("~" if self.negated else "") + str(self.atom)

    __repr__ = __str__


@dataclass(frozen=True)
class Clause:
    """子句：文字的集合（析取范式）"""
    literals: FrozenSet[Literal]

    def __str__(self) -> str:
        if not self.literals:
            return "□"          # 空子句 = 恒假
        return " | ".join(sorted(str(l) for l in self.literals))

    __repr__ = __str__

    def __len__(self) -> int:
        return len(self.literals)


# --------------------------------------------------------------------------
# 二、合一算法（Robinson's Unification）
# --------------------------------------------------------------------------


def walk(t: Term, subst: Dict[str, Term]) -> Term:
    """沿替换链解引用变量"""
    while t.is_var and t.name in subst:
        t = subst[t.name]
    return t


def _occurs(var_name: str, t: Term, subst: Dict[str, Term]) -> bool:
    """occurs check：变量是否出现在项中（防止 ?x = f(?x) 这类无限项）"""
    t = walk(t, subst)
    if t.is_var:
        return t.name == var_name
    return any(_occurs(var_name, a, subst) for a in t.args)


def _unify(x: Term, y: Term, subst: Dict[str, Term]) -> bool:
    x = walk(x, subst)
    y = walk(y, subst)
    if x == y:
        return True
    if x.is_var:
        if _occurs(x.name, y, subst):
            return False
        subst[x.name] = y
        return True
    if y.is_var:
        if _occurs(y.name, x, subst):
            return False
        subst[y.name] = x
        return True
    if x.name != y.name or len(x.args) != len(y.args):
        return False
    for a, b in zip(x.args, y.args):
        if not _unify(a, b, subst):
            return False
    return True


def unify_terms(x: Term, y: Term) -> Optional[Dict[str, Term]]:
    subst: Dict[str, Term] = {}
    return subst if _unify(x, y, subst) else None


def unify_atoms(a1: Atom, a2: Atom) -> Optional[Dict[str, Term]]:
    """对两个原子公式做合一；谓词名、元数必须一致"""
    if a1.pred != a2.pred or len(a1.args) != len(a2.args):
        return None
    subst: Dict[str, Term] = {}
    for x, y in zip(a1.args, a2.args):
        if not _unify(x, y, subst):
            return None
    return subst


# --------------------------------------------------------------------------
# 三、替换应用
# --------------------------------------------------------------------------


def apply_term(t: Term, subst: Dict[str, Term]) -> Term:
    t = walk(t, subst)
    if not t.args:
        return t
    return Term(t.name, tuple(apply_term(a, subst) for a in t.args))


def apply_atom(a: Atom, subst: Dict[str, Term]) -> Atom:
    return Atom(a.pred, tuple(apply_term(x, subst) for x in a.args))


def apply_literal(l: Literal, subst: Dict[str, Term]) -> Literal:
    return Literal(apply_atom(l.atom, subst), l.negated)


# --------------------------------------------------------------------------
# 四、字符串解析器（递归下降）
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\s*(~|\(|\)|,|\||[A-Za-z_?][A-Za-z0-9_?]*)")


def tokenize(text: str) -> List[str]:
    tokens: List[str] = []
    pos, text = 0, text.strip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise ValueError(f"无法解析的字符: {text[pos:]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    return tokens


def _parse_term(tokens: List[str], i: int) -> Tuple[Term, int]:
    name = tokens[i]
    i += 1
    args: List[Term] = []
    if i < len(tokens) and tokens[i] == "(":
        i += 1
        while True:
            t, i = _parse_term(tokens, i)
            args.append(t)
            if tokens[i] == ",":
                i += 1
                continue
            if tokens[i] == ")":
                i += 1
                break
            raise ValueError(f"项解析错误: {tokens[i]!r}")
    if name.startswith("?"):
        return Var(name), i
    return (Func(name, *args) if args else Const(name)), i


def _parse_literal(tokens: List[str], i: int) -> Tuple[Literal, int]:
    neg = False
    if tokens[i] == "~":
        neg = True
        i += 1
    name = tokens[i]
    i += 1
    args: List[Term] = []
    if i < len(tokens) and tokens[i] == "(":
        i += 1
        while True:
            t, i = _parse_term(tokens, i)
            args.append(t)
            if tokens[i] == ",":
                i += 1
                continue
            if tokens[i] == ")":
                i += 1
                break
            raise ValueError(f"原子解析错误: {tokens[i]!r}")
    return Literal(Atom(name, tuple(args)), neg), i


def parse_clause(text: str) -> Clause:
    """解析一个子句字符串，例如 '~Overheat(?x) | BearingWear(?x)'"""
    tokens = tokenize(text)
    lits: List[Literal] = []
    i = 0
    while True:
        lit, i = _parse_literal(tokens, i)
        lits.append(lit)
        if i < len(tokens) and tokens[i] == "|":
            i += 1
            continue
        break
    if i != len(tokens):
        raise ValueError(f"子句解析未结束: {text}")
    return Clause(frozenset(lits))


def parse_atom(text: str) -> Atom:
    """解析一个原子公式，例如 'CriticalFault(M1)'"""
    lit, i = _parse_literal(tokenize(text), 0)
    if lit.negated:
        raise ValueError("parse_atom 不接受否定文字")
    return lit.atom


def negate_goal_text(text: str) -> Clause:
    """把目标原子变成否定子句（反证法用）"""
    atom = parse_atom(text)
    return Clause(frozenset({Literal(atom, True)}))