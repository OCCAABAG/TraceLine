"""重建开发集、遗传搜索、消融实验和逐条预测。仅使用 Python 标准库。"""
import csv
import json
import random
from collections import Counter

from cases import SUPPORT, generate
from engine import CACHE, DEFAULT, STEP, HOPS, decide, diagnose, loss, retrieve
from knowledge import ROOT, CARDS, WORDS, OUTSIDE

RESULTS = ROOT/'results'


def tune(dev):
    # 在固定图中每个假设最优拓扑代价恒定。拟合时复用反向 BFS 的距离。
    samples = [(retrieve(row['text']), row['gold']) for row in dev]

    def fitness(weights):
        valid = 0
        wrong = 0
        for (options, pos, neg, _), gold in samples:
            scores = [(1-loss(c, weights)-STEP*(1+HOPS[CARDS[c.code][0]]), c)
                      for c in options]
            scores.sort(key=lambda x: (-x[0], x[1].code))
            answer = decide(scores, pos, neg, weights)[0]
            valid += answer == gold
            wrong += bool(answer and answer != gold)
        return valid - wrong

    rng = random.Random(2026)
    ranges = [(0.04, 1.)]*4 + [(0.22, 0.64), (0.02, 0.26)]
    population = [DEFAULT] + [tuple(round(rng.uniform(a, b), 4) for a, b in ranges)
                              for _ in range(23)]
    curve = []
    for generation in range(16):
        ranked = sorted(((fitness(p), p) for p in population), reverse=True)
        curve.append(ranked[0][0])
        parents = [p for _, p in ranked[:6]]
        population = parents[:2]
        while len(population) < 24:
            a, b = rng.sample(parents, 2)
            child = []
            for x, y, (lo, hi) in zip(a, b, ranges):
                v = rng.choice((x, y))
                if rng.random() < 0.25:
                    v += rng.gauss(0, (hi-lo)*0.12)
                child.append(round(max(lo, min(hi, v)), 4))
            population.append(tuple(child))
    return parents[0], curve


def measure(items):
    total = len(items)
    known = sum(bool(r['gold']) for r in items)
    answered = sum(bool(r['pred']) for r in items)
    hits = sum(bool(r['gold']) and r['gold'] == r['pred'] for r in items)
    false = sum(not r['gold'] and bool(r['pred']) for r in items)
    correct = sum(r['gold'] == r['pred'] for r in items)

    def pct(n, d):
        return round(100*n/d, 2) if d else None

    return dict(n=total, known=known, answered=answered, hits=hits, wrong=answered-hits,
                false=false, correct=correct, accuracy=pct(correct, total),
                recall=pct(hits, known), coverage=pct(answered, total),
                risk=pct(answered-hits, answered), false_rate=pct(false, total-known),
                expanded=round(sum(r['expanded'] for r in items)/total, 2))


def experiment(test, mode, weights):
    rows = []
    if mode == 'manual':
        weights = DEFAULT
    elif mode == 'no_contrast':
        weights = (*weights[:3], 0, *weights[4:])
    for row in test:
        text = row['text']
        result = diagnose(text, weights, semantic=mode != 'literal',
                          calibrate=mode != 'raw', use_h=mode != 'uniform')
        pred = result['code']
        if mode == 'rules':
            pos = retrieve(text)[1]
            match = [c for c, card in CARDS.items() if set(card[2][:2]) <= pos]
            pred = match[0] if len(match) == 1 else ''
        elif mode == 'open' and result['candidates']:
            pred = result['candidates'][0]['code']
        rows.append(dict(**row, method=mode, pred=pred, correct=int(pred == row['gold']),
                         expanded=0 if mode == 'rules' else result['expanded']))
    return rows


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf8')


def main():
    RESULTS.mkdir(exist_ok=True)
    dev = generate('dev')
    weights, curve = tune(dev)
    test = generate('test')
    dump(ROOT/'data/cases.json', dict(support=SUPPORT, dev=dev, test=test))
    metrics = {}
    logs = []
    for mode, label in [('rules', '核心规则'), ('manual', '固定权重'), ('literal', '去语义引导'),
                        ('raw', '去原型校准'), ('no_contrast', '去对比检索'),
                        ('open', '去拒答'), ('uniform', '一致代价'), ('full', '完整方法')]:
        batch = experiment(test, mode, weights)
        metrics[mode] = dict(label=label, **measure(batch))
        logs.extend(batch)
        print(label, metrics[mode])
    groups = {g: measure([r for r in batch if r['kind'] == g])
              for g in Counter(r['kind'] for r in batch)}
    targets = {word: k for k, values in WORDS.items() for word in values[1:]}
    targets.update(dict.fromkeys(OUTSIDE, 'z'))
    mistakes = {t: [k, CACHE['mapping'][t]] for t, k in targets.items()
                if k != CACHE['mapping'][t]}
    dump(RESULTS/'metrics.json', dict(weights=weights, curve=curve, dev=len(dev), test=len(test),
                                    methods=metrics, groups=groups, mapping_errors=mistakes))
    with (RESULTS/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(logs[0]))
        writer.writeheader()
        writer.writerows(logs)
    print('Weights:', weights, 'Fitness:', curve)


if __name__ == '__main__':
    main()
