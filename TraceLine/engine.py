"""从词项到证据路径。推理函数不读取测试标签。"""
from collections import defaultdict, deque
from dataclasses import dataclass
import heapq
import json
import math
import re

from knowledge import ROOT, SIGNALS, CARDS, EDGES
from cases import SUPPORT

CACHE = json.loads((ROOT/'data/semantic.json').read_text(encoding='utf8'))
CACHE['mapping'].update(json.loads((ROOT/'data/audit.json').read_text(encoding='utf8'))['mapping'])
DIRECT = {word: k for k, word in SIGNALS.items()}
DEST = '生产线'
STEP = 0.025
# 覆盖、规则、原型、对比检索、最低分、最小分差
DEFAULT = (0.30, 0.10, 0.30, 0.30, 0.46, 0.11)
NAMES = {v[0]: k for k, v in CARDS.items()}
GRAPH = defaultdict(list)
BACK = defaultdict(list)
for start, rel, end in EDGES:
    GRAPH[start].append((rel, end))
    BACK[end].append(start)


def distances():
    hops = {DEST: 0}
    queue = deque([DEST])
    while queue:
        node = queue.popleft()
        for parent in BACK[node]:
            if parent not in hops:
                hops[parent] = hops[node]+1
                queue.append(parent)
    return hops


HOPS = distances()


def parse(text, semantic=True):
    pos, neg, terms = set(), set(), []
    for term in re.split(r'[，,。；;、\n]+', text):
        term = term.strip()
        if not term:
            continue
        match = re.match(r'^(未见|没有出现|否认|未出现|无|不是|没有|未)(.+)$', term)
        word = (match[2] if match else term).strip()
        key = DIRECT.get(word)
        source = '标准词'
        if key is None and semantic:
            key = CACHE['mapping'].get(word)
            source = 'Qwen'
        if key in SIGNALS:
            (neg if match else pos).add(key)
        else:
            key, source = None, '未匹配'
        terms.append(dict(word=term, signal=SIGNALS.get(key, ''), source=source, neg=bool(match)))
    return pos, neg, terms


def paths(observed, losses, use_h, limit=2):
    """A* 的后段。保留故障身份，避免共用滚筒时丢掉另一种解释。"""
    heap, best, found = [], {}, {}
    expanded = 0

    def push(cost, code, node, chain):
        if cost >= best.get((code, node), math.inf) or node not in HOPS:
            return
        best[code, node] = cost
        h = HOPS[node] * STEP if use_h else 0
        heapq.heappush(heap, (cost+h, cost, code, node, chain))

    for key in observed:
        node = SIGNALS[key]
        for rel, name in GRAPH[node]:
            c = NAMES[name]
            if c in losses:
                push(losses[c]+STEP, c, name, ((node, rel, name),))
    while heap:
        _, g, code, node, chain = heapq.heappop(heap)
        if code in found or g > best[code, node]:
            continue
        expanded += 1
        if node == DEST:
            found[code] = (g, chain)
            if len(found) == min(limit, len(losses)):
                break
            continue
        for rel, nxt in GRAPH[node]:
            push(g+STEP, code, nxt, chain+((node, rel, nxt),))
    return found, expanded


def similarity(observed, vector):
    norm = math.sqrt(len(observed) * sum(v*v for v in vector.values()))
    return sum(vector.get(k, 0) for k in sorted(observed)) / norm if norm else 0


def prototype(code, calibrate):
    samples = SUPPORT[code]
    rates = {k: sum(k in row for row in samples)/len(samples) for k in CARDS[code][2]}
    return {k: 0.5*(1+f) if calibrate else f for k, f in rates.items()}


@dataclass(frozen=True)
class Candidate:
    code: str
    features: tuple
    hit: tuple
    support: str
    against: str
    contrast: float
    independent: str


def retrieve(text, semantic=True, calibrate=True):
    pos, neg, terms = parse(text, semantic)
    codes = tuple(c for c, card in CARDS.items() if pos.intersection(card[2]))
    nearest = {}
    for c, records in SUPPORT.items():
        nearest[c] = max((similarity(pos, dict.fromkeys(row, 1)), c + '-' + str(i))
                         for i, row in enumerate(records, 1))
    candidates = []
    for c in codes:
        keys = CARDS[c][2]
        hit = tuple(k for k in keys if k in pos)
        same, support = nearest[c]
        rival, against = max(v for k, v in nearest.items() if k != c)
        recall = len(hit) / len(pos)
        core = float(set(keys[:2]) <= pos)
        proto = similarity(pos, prototype(c, calibrate))
        delta = same - rival
        features = (recall, core, proto, (1+delta)*0.5)
        # 检索另一类能否用独立于本类的两条信号形成完整解释。
        alternatives = [(nearest[k][0], k) for k, other in CARDS.items() if k != c
                        and len(pos.intersection(other[2]).difference(keys)) >= 2
                        and len(set(hit).difference(other[2])) >= 2]
        independent = max(alternatives)[1] if alternatives else ''
        candidates.append(Candidate(c, features, hit, support, against, delta, independent))
    return candidates, pos, neg, terms


def loss(c, weights):
    return 1 - sum(w*f for w, f in zip(weights[:4], c.features)) / sum(weights[:4])


def rank(candidates, weights, pos, use_h=True):
    losses = {c.code: loss(c, weights) for c in candidates}
    chains, expanded = paths(sorted(pos), losses, use_h)
    lookup = {c.code: c for c in candidates}
    return [(1-cost, lookup[k]) for k, (cost, _) in chains.items()], chains, expanded


def decide(ranked, pos, neg, weights, guard=True):
    if not ranked:
        return '', '没有找到可追溯到生产线的信号，请使用下方标准词。'
    value, top = ranked[0]
    if guard:
        if pos & neg:
            return '', '同一信号被同时肯定和否定，请核对原始记录。'
        if len(top.hit) < 2:
            return '', '只有一条支持线索，至少需要两个不同的信号。'
        if sum(set(card[2][:2]) <= pos for card in CARDS.values()) > 1:
            return '', '两条以上核心规则同时成立，请分别核对各组记录。'
        if weights[3] and top.independent:
            return '', '另有独立证据支持' + CARDS[top.independent][0] + '，无法作单一归因。'
        if value < weights[4]:
            return '', '首选路径得分低于阈值，需要补充证据。'
        if len(ranked) > 1 and value - ranked[1][0] < weights[5]:
            return '', '前两条路径的分差过小，暂时无法区分。'
    return top.code, '已找到相互支持的观测和完整的传播路径。'


def diagnose(text, weights=DEFAULT, semantic=True, calibrate=True, use_h=True):
    candidates, pos, neg, terms = retrieve(text, semantic, calibrate)
    ranked, chains, expanded = rank(candidates, weights, pos, use_h)
    code, reason = decide(ranked, pos, neg, weights)
    evidence = []
    for value, c in ranked:
        name, part, keys, note = CARDS[c.code]
        evidence.append(dict(code=c.code, name=name, part=part, score=round(value, 4),
                             hit=[SIGNALS[k] for k in c.hit], path=chains[c.code][1], note=note,
                             missing=[SIGNALS[k] for k in keys if k not in pos|neg],
                             features=[round(f, 4) for f in c.features],
                             support=c.support, against=c.against, independent=c.independent, contrast=round(c.contrast, 4)))
    return dict(code=code, name=CARDS[code][0] if code else '暂不归因', reason=reason,
                terms=terms, expanded=expanded, candidates=evidence,
                gap=round(ranked[0][0]-ranked[1][0], 4) if len(ranked)>1 else None,
                floor=weights[4], margin=weights[5])


def load_weights():
    return tuple(json.loads((ROOT/'results/metrics.json').read_text(encoding='utf8'))['weights'])
