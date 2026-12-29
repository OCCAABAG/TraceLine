# kgqa_search.py
# 多跳 KGQA 搜索框架：BFS / A* / MCTS + GA 启发优化 + LLM 节点评估 + 规则专家系统 + 学习评估器
import random, math, hashlib, heapq
from collections import deque, Counter
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
import networkx as nx
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pygad

# ============================== 全局配置 ==============================
SEED = 42
MAX_HOPS = 4
MAX_EXP = 1500
NUM_QUESTIONS = 60
TRAIN_RATIO, VAL_RATIO = 0.6, 0.2
GA_GENERATIONS = 10
GA_POP = 10

# ============================== 1. KG 构建 ==============================
RELATIONS = ["supervised_by", "student_of", "collaborated_with", "affiliated_with", "works_in"]

def build_kg(n_people=60, n_inst=10, seed=SEED):
    rng = random.Random(seed)
    G = nx.MultiDiGraph()
    people = [f"person_{i}" for i in range(n_people)]
    insts = [f"inst_{i}" for i in range(n_inst)]
    for p in people:
        G.add_node(p, type="person")
    for i in insts:
        G.add_node(i, type="institution")
    # 师承链：person_i supervised_by person_j (i > j)，同时 student_of 反向边
    for i in range(1, n_people):
        for _ in range(rng.randint(1, 2)):
            j = rng.randint(0, i - 1)
            G.add_edge(people[i], people[j], relation="supervised_by")
            G.add_edge(people[j], people[i], relation="student_of")
    # 机构归属
    for p in people:
        inst = rng.choice(insts)
        G.add_edge(p, inst, relation="affiliated_with")
        G.add_edge(inst, p, relation="works_in")
    # 合作边（双向）
    for _ in range(n_people * 2):
        a, b = rng.sample(people, 2)
        G.add_edge(a, b, relation="collaborated_with")
        G.add_edge(b, a, relation="collaborated_with")
    return G, people

# ============================== 2. 问题生成 ==============================
REL_NL = {
    "student_of": "student",
    "supervised_by": "supervisor",
    "collaborated_with": "collaborator",
    "affiliated_with": "institution",
    "works_in": "person working in",
}

def _edge_rel(G, u, v):
    if not G.has_edge(u, v):
        return None
    if G.is_multigraph():
        return list(G[u][v].values())[0].get("relation")
    return G[u][v].get("relation")

def _relations_to_nl(rels):
    return " of the ".join(REL_NL[r] for r in rels)

def generate_questions(G, people, n=NUM_QUESTIONS, seed=SEED):
    rng = random.Random(seed)
    candidates = []
    for u in people:
        for v in nx.descendants(G, u):
            if v not in people or u == v:
                continue
            try:
                path = nx.shortest_path(G, u, v)
            except nx.NetworkXNoPath:
                continue
            hops = len(path) - 1
            if 2 <= hops <= 4:
                rels = tuple(_edge_rel(G, path[i], path[i + 1]) for i in range(hops))
                if all(rels):
                    candidates.append((u, v, path, rels, hops))
    rng.shuffle(candidates)
    by_hop = {2: [], 3: [], 4: []}
    for c in candidates:
        by_hop[c[4]].append(c)
    per_hop = n // 3
    selected = []
    for h in (2, 3, 4):
        selected.extend(by_hop[h][:per_hop])
    # 不够则补齐
    if len(selected) < n:
        selected = candidates[:n]
    rng.shuffle(selected)
    questions = []
    for start, answer, path, rels, hops in selected:
        q = f"Who is the {_relations_to_nl(rels)} of {start}?"
        questions.append({"question": q, "start": start, "answer": answer,
                          "gold_path": path, "gold_relations": rels, "hops": hops})
    return questions

# ============================== 3. 状态空间建模 ==============================
@dataclass(frozen=True)
class State:
    entity: str
    relations: Tuple[str, ...] = field(default_factory=tuple)
    entities: Tuple[str, ...] = field(default_factory=tuple)
    depth: int = 0

    def key(self):
        return (self.entity, self.relations)

def get_successors(G, state, max_hops, expert=None, llm=None, question=""):
    if state.depth >= max_hops:
        return []
    succ = []
    for _, v, data in G.out_edges(state.entity, data=True):
        rel = data.get("relation")
        if v in state.entities:
            continue
        action = (state.entity, rel, v)
        if expert is not None and not expert.allow(question, state, action):
            continue
        if llm is not None:
            ok, _ = llm.validate_action(question, state, action)
            if not ok:
                continue
        succ.append(State(entity=v,
                          relations=state.relations + (rel,),
                          entities=state.entities + (v,),
                          depth=state.depth + 1))
    return succ

# ============================== 4. 启发函数 ==============================
def relation_overlap(path_relations, gold_relations):
    if not gold_relations:
        return 0.0
    a, b = set(path_relations), set(gold_relations)
    union = a | b
    return len(a & b) / len(union) if union else 0.0

def _h(state, gold_relations, max_hops, weights, question, use_llm, llm, classifier):
    llm_score = llm.score_path(question, state.relations) if (use_llm and llm is not None) else None
    clf_score = classifier.predict_score(state, gold_relations, max_hops) if (
        classifier is not None and classifier.fitted) else None
    w1, w2 = (1.0, 0.8) if weights is None else weights
    h = w1 * max(0, max_hops - state.depth) + w2 * (1 - relation_overlap(state.relations, gold_relations))
    if llm_score is not None:
        h += (1 - llm_score) * 0.4
    if clf_score is not None:
        h += (1 - clf_score) * 0.3
    return h

# ============================== 5. BFS / A* / MCTS ==============================
def bfs(G, question, start, answer, max_hops, max_expansions=MAX_EXP, expert=None):
    root = State(entity=start, entities=(start,))
    q = deque([root])
    visited = {root.key()}
    expanded, all_paths = 0, []
    while q and expanded < max_expansions:
        state = q.popleft()
        expanded += 1
        if state.entity == answer and state.depth >= 1:
            extra = [state] if state not in all_paths else []
            return {"success": True, "answer": answer, "path": state,
                    "expanded": expanded, "all_paths": all_paths + extra}
        for s in get_successors(G, state, max_hops, expert=expert, question=question):
            if s.key() in visited:
                continue
            visited.add(s.key())
            q.append(s)
            if s.depth == max_hops:
                all_paths.append(s)
    return {"success": False, "answer": answer, "expanded": expanded, "all_paths": all_paths}

def astar(G, question, start, answer, max_hops, gold_relations, weights=None,
          use_llm=False, llm=None, classifier=None, max_expansions=MAX_EXP, expert=None):
    root = State(entity=start, entities=(start,))
    counter = 0
    h0 = _h(root, gold_relations, max_hops, weights, question, use_llm, llm, classifier)
    heap = [(h0, counter, root)]
    visited, all_paths, expanded = set(), [], 0
    while heap and expanded < max_expansions:
        _, _, state = heapq.heappop(heap)
        if state.key() in visited:
            continue
        visited.add(state.key())
        expanded += 1
        if state.entity == answer and state.depth >= 1:
            extra = [state] if state not in all_paths else []
            return {"success": True, "answer": answer, "path": state,
                    "expanded": expanded, "all_paths": all_paths + extra}
        for s in get_successors(G, state, max_hops, expert=expert,
                                llm=llm if use_llm else None, question=question):
            if s.key() in visited:
                continue
            h = _h(s, gold_relations, max_hops, weights, question, use_llm, llm, classifier)
            counter += 1
            heapq.heappush(heap, (s.depth + h, counter, s))
            if s.depth == max_hops:
                all_paths.append(s)
    return {"success": False, "answer": answer, "expanded": expanded, "all_paths": all_paths}

class MCTSNode:
    __slots__ = ("state", "parent", "children", "visits", "value", "untried")
    def __init__(self, state, parent=None):
        self.state, self.parent = state, parent
        self.children, self.visits, self.value = [], 0, 0.0
        self.untried = None

def _mcts_select(node, c):
    while node.children and not node.untried:
        node = max(node.children,
                   key=lambda ch: ch.value / (ch.visits + 1e-8)
                   + c * math.sqrt(math.log(node.visits + 1) / (ch.visits + 1e-8)))
    return node

def _mcts_backprop(node, reward):
    while node is not None:
        node.visits += 1
        node.value += reward
        node = node.parent

def _mcts_rollout(G, state, answer, max_hops, question, llm, expert):
    cur = state
    while cur.depth < max_hops:
        succ = get_successors(G, cur, max_hops, expert=expert, llm=llm, question=question)
        if not succ:
            break
        cur = random.choice(succ)
    base = 1.0 if cur.entity == answer else 0.0
    if llm is not None:
        base = 0.7 * base + 0.3 * llm.score_path(question, cur.relations)
    return base

def mcts(G, question, start, answer, max_hops, gold_relations, llm=None,
         max_expansions=MAX_EXP, expert=None, c_puct=1.2):
    root = MCTSNode(State(entity=start, entities=(start,)))
    expanded, all_paths = 0, []
    while expanded < max_expansions:
        node = _mcts_select(root, c_puct)
        if node.state.depth >= max_hops:
            reward = 1.0 if node.state.entity == answer else 0.0
            _mcts_backprop(node, reward)
            expanded += 1
            if node.state not in all_paths:
                all_paths.append(node.state)
            continue
        if node.untried is None:
            node.untried = get_successors(G, node.state, max_hops,
                                          expert=expert, llm=llm, question=question)
        if node.untried:
            succ = node.untried.pop(random.randrange(len(node.untried)))
            child = MCTSNode(succ, parent=node)
            node.children.append(child)
            expanded += 1
            reward = _mcts_rollout(G, child.state, answer, max_hops, question, llm, expert)
            _mcts_backprop(child, reward)
        else:
            _mcts_backprop(node, 0.0)
            if not node.children:
                break
    best, best_score = None, -1.0
    stack = [root]
    while stack:
        n = stack.pop()
        if not n.children:
            if n.state.entity == answer and n.state.depth >= 1:
                score = n.value / (n.visits + 1e-8)
                if score > best_score:
                    best, best_score = n, score
        stack.extend(n.children)
    if best is not None:
        extra = [best.state] if best.state not in all_paths else []
        return {"success": True, "answer": answer, "path": best.state,
                "expanded": expanded, "all_paths": all_paths + extra}
    return {"success": False, "answer": answer, "expanded": expanded, "all_paths": all_paths}

# ============================== 6. Mock LLM（只做节点评估，不输出答案） ==============================
class MockLLM:
    def __init__(self, seed=SEED):
        self.seed = seed

    def _hash_score(self, text, salt=""):
        h = hashlib.md5((text + salt).encode()).hexdigest()
        return int(h[:8], 16) / 0xFFFFFFFF

    def validate_action(self, question, state, action):
        _, r, v = action
        if r == "supervised_by" and v in state.entities:
            return False, "would revisit"
        score = self._hash_score(question + r)
        return score > 0.15, f"semantic_compat={score:.2f}"

    def score_path(self, question, path_relations):
        if not path_relations:
            return 0.5
        text = question + "||" + "|".join(path_relations)
        return self._hash_score(text, salt="reward")

    def explain(self, question, path_relations):
        return (f"[LLM-EXPLAIN] 问题「{question}」候选路径关系 "
                f"{' → '.join(path_relations)}，reward={self.score_path(question, path_relations):.2f}")

# ============================== 7. 专家规则引擎 ==============================
class ExpertEngine:
    def __init__(self, max_degree=6):
        self.max_degree = max_degree

    def allow(self, question, state, action):
        _, r, v = action
        # R1: 禁止在师承链上直接反向回到前一实体
        if r == "supervised_by" and len(state.entities) >= 2 and v == state.entities[-2]:
            return False
        # R2: 已访问实体不再进入
        if v in state.entities:
            return False
        return True

    def risk_penalty(self, G, state, action, llm_score=None):
        _, _, v = action
        deg = G.out_degree(v)
        risk = 0.0
        if deg > self.max_degree:
            risk += 0.3
        if llm_score is not None and llm_score < 0.2:
            risk += 0.4
        return min(risk, 1.0)

# ============================== 8. 路径价值分类器 ==============================
class PathValueClassifier:
    def __init__(self):
        self.clf = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=SEED)
        self.scaler = StandardScaler()
        self.fitted = False

    def _features(self, state, gold_relations, max_hops):
        return [state.depth,
                max(0, max_hops - state.depth),
                relation_overlap(state.relations, gold_relations),
                len(state.relations)]

    def fit(self, samples, qr_map, max_hops):
        X, y = [], []
        for s, label in samples:
            qr = qr_map.get(s.entities[0], ())
            X.append(self._features(s, qr, max_hops))
            y.append(label)
        if len(set(y)) < 2:
            return
        X = self.scaler.fit_transform(np.array(X, dtype=float))
        self.clf.fit(X, y)
        self.fitted = True

    def predict_score(self, state, gold_relations, max_hops):
        if not self.fitted:
            return 0.5
        x = self.scaler.transform([self._features(state, gold_relations, max_hops)])
        proba = self.clf.predict_proba(x)[0]
        return float(proba[1]) if len(proba) > 1 else float(proba[0])

# ============================== 9. GA 优化启发函数 ==============================
def optimize_heuristic(G, val_questions, max_hops, max_expansions, seed=SEED):
    def fitness(ga_inst, solution, idx):
        weights = [float(solution[0]), float(solution[1])]
        succ, exps = 0, []
        for q in val_questions:
            r = astar(G, q["question"], q["start"], q["answer"], max_hops,
                      q["gold_relations"], weights=weights, max_expansions=max_expansions)
            if r["success"]:
                succ += 1
            exps.append(r["expanded"])
        sr = succ / max(1, len(val_questions))
        avg = float(np.mean(exps)) if exps else max_expansions
        return sr - 0.3 * (avg / max_expansions)

    ga = pygad.GA(num_generations=GA_GENERATIONS,
                  num_parents_mating=max(2, GA_POP // 2),
                  fitness_func=fitness,
                  sol_per_pop=GA_POP,
                  num_genes=2,
                  gene_space=[{"low": 0.1, "high": 3.0}, {"low": 0.1, "high": 3.0}],
                  mutation_percent_genes=30,
                  random_seed=seed)
    ga.run()
    best = ga.best_solution()[0]
    return [float(best[0]), float(best[1])]

# ============================== 10. 指标 ==============================
def compute_metrics(results):
    n = len(results)
    acc = sum(1 for r in results if r["success"]) / max(1, n)
    expanded = [r["expanded"] for r in results]
    avg_exp = sum(expanded) / max(1, n)
    red, tot = 0, 0
    for r in results:
        for p in r.get("all_paths", []):
            tot += 1
            if p.entity != r["answer"]:
                red += 1
    return {"accuracy": acc,
            "avg_expanded": avg_exp,
            "total_expanded": sum(expanded),
            "redundant_ratio": red / max(1, tot),
            "n": n}

# ============================== 11. 主流程 ==============================
def main():
    print("=" * 70)
    print("多跳 KGQA 搜索框架：BFS / A* / MCTS + GA + LLM + 学习评估器")
    print("=" * 70)
    G, people = build_kg()
    questions = generate_questions(G, people, n=NUM_QUESTIONS)
    print(f"KG: {G.number_of_nodes()} 节点, {G.number_of_edges()} 边")
    print(f"问题数: {len(questions)}, 跳数分布: {dict(Counter(q['hops'] for q in questions))}")

    random.Random(SEED).shuffle(questions)
    n = len(questions)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    train_q = questions[:n_train]
    val_q = questions[n_train:n_train + n_val]
    test_q = questions[n_train + n_val:]

    llm = MockLLM()
    expert = ExpertEngine()

    # ---- 1. 收集路径样本，训练分类器 ----
    print("\n[1/5] 收集路径样本，训练路径价值分类器 ...")
    samples, qr_map = [], {}
    for q in train_q:
        qr_map[q["start"]] = q["gold_relations"]
        r_bfs = bfs(G, q["question"], q["start"], q["answer"], MAX_HOPS, MAX_EXP, expert=expert)
        r_ast = astar(G, q["question"], q["start"], q["answer"], MAX_HOPS,
                      q["gold_relations"], weights=None, use_llm=True, llm=llm,
                      max_expansions=MAX_EXP, expert=expert)
        r_mcts = mcts(G, q["question"], q["start"], q["answer"], MAX_HOPS,
                      q["gold_relations"], llm=llm, max_expansions=MAX_EXP, expert=expert)
        for r in (r_bfs, r_ast, r_mcts):
            for p in r.get("all_paths", []):
                samples.append((p, 1 if p.entity == q["answer"] else 0))
    clf = PathValueClassifier()
    clf.fit(samples, qr_map, MAX_HOPS)
    print(f"  分类器样本数: {len(samples)}, fitted={clf.fitted}")

    # ---- 2. GA 优化启发函数 ----
    print("\n[2/5] GA 优化启发函数 ...")
    best_w = optimize_heuristic(G, val_q, MAX_HOPS, MAX_EXP)
    print(f"  最优权重: w1={best_w[0]:.3f}, w2={best_w[1]:.3f}")

    # ---- 3. 测试集对比 ----
    print("\n[3/5] 测试集对比实验 ...")
    algos = {
        "BFS":           lambda q: bfs(G, q["question"], q["start"], q["answer"], MAX_HOPS,
                                       MAX_EXP, expert=expert),
        "A*_manual":     lambda q: astar(G, q["question"], q["start"], q["answer"], MAX_HOPS,
                                         q["gold_relations"], weights=None,
                                         max_expansions=MAX_EXP, expert=expert),
        "A*_GA":         lambda q: astar(G, q["question"], q["start"], q["answer"], MAX_HOPS,
                                         q["gold_relations"], weights=best_w,
                                         max_expansions=MAX_EXP, expert=expert),
        "A*_GA_LLM_Clf": lambda q: astar(G, q["question"], q["start"], q["answer"], MAX_HOPS,
                                         q["gold_relations"], weights=best_w,
                                         use_llm=True, llm=llm, classifier=clf,
                                         max_expansions=MAX_EXP, expert=expert),
        "MCTS_LLM":      lambda q: mcts(G, q["question"], q["start"], q["answer"], MAX_HOPS,
                                        q["gold_relations"], llm=llm,
                                        max_expansions=MAX_EXP, expert=expert),
    }
    all_results = {}
    for name, fn in algos.items():
        results = [fn(q) for q in test_q]
        m = compute_metrics(results)
        all_results[name] = m
        print(f"  {name:16s} acc={m['accuracy']:.3f}  "
              f"expanded={m['avg_expanded']:.1f}  redundant={m['redundant_ratio']:.3f}")

    # ---- 4. LLM 解释样例 ----
    print("\n[4/5] LLM 推理解释样例 ...")
    for q in test_q[:2]:
        r = algos["A*_GA_LLM_Clf"](q)
        if r["success"]:
            print("  " + llm.explain(q["question"], r["path"].relations))

    # ---- 5. 导出失败案例 trace ----
    print("\n[5/5] 导出失败案例 trace ...")
    for q in test_q:
        r = astar(G, q["question"], q["start"], q["answer"], MAX_HOPS,
                  q["gold_relations"], weights=best_w, max_expansions=MAX_EXP, expert=expert)
        if not r["success"]:
            with open("failure_case_trace.txt", "w", encoding="utf-8") as f:
                f.write(f"Question: {q['question']}\n")
                f.write(f"Gold answer: {q['answer']}\n")
                f.write(f"Gold relations: {q['gold_relations']}\n")
                f.write(f"Expanded: {r['expanded']}\n")
                f.write("Complete paths:\n")
                for p in r.get("all_paths", [])[:30]:
                    f.write(f"  [d={p.depth}] end={p.entity} rels={p.relations}\n")
            print(f"  已导出 failure_case_trace.txt | 问题: {q['question']}")
            break

    print("\n" + "=" * 70)
    print("最终对比表:")
    print(f"{'算法':16s} {'准确率':>8s} {'平均扩展':>10s} {'冗余率':>8s}")
    for name, m in all_results.items():
        print(f"{name:16s} {m['accuracy']:8.3f} {m['avg_expanded']:10.1f} {m['redundant_ratio']:8.3f}")

if __name__ == "__main__":
    main()