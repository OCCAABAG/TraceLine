"""固定权重后的补充复核。独立措辞，不重复调参。"""
from itertools import combinations

from evaluate import experiment, measure, dump, RESULTS
from engine import load_weights, CACHE
from knowledge import CARDS, AUDIT, ROOT


def build():
    rows = []

    def add(kind, keys, gold=''):
        text = '，'.join(AUDIT[k] for k in keys)
        rows.append(dict(id=f'hold-{len(rows)+1:03}', text=text, kind=kind, gold=gold))

    for c, card in CARDS.items():
        for n in (2, 3):
            for pair in combinations(card[2], n):
                add('单类', pair, c)
    for a, b in combinations(CARDS.values(), 2):
        keys = [k for k in a[2] if k not in b[2]][:2] + [k for k in b[2] if k not in a[2]][:2]
        add('双类', keys)
    for key in AUDIT:
        add('单条', key)
    return rows


def main():
    test = build()
    weights = load_weights()
    summary = {}
    for mode in ('open', 'no_contrast', 'full'):
        items = experiment(test, mode, weights)
        summary[mode] = measure(items)
        print(mode, summary[mode])
    dump(ROOT/'data/holdout.json', items)
    mistakes = {phrase: [k, CACHE['mapping'][phrase]]
                for k, phrase in AUDIT.items() if CACHE['mapping'][phrase] != k}
    dump(RESULTS/'holdout.json', dict(methods=summary, mapping_errors=mistakes))


if __name__ == '__main__':
    main()
