"""构造可审核的教学样本。标签取自注入设定，拒答用空字符串表示。"""
from itertools import combinations
import random

from knowledge import CARDS, WORDS, OUTSIDE

# 五条支持记录。故意保留传感器共现频率的不均衡。
SUPPORT = {c: [keys[0:2], keys[:3], keys[1:3], keys[1:], keys[:2]+keys[3]]
           for c, (_, _, keys, _) in CARDS.items()}


def generate(split):
    if split not in ('dev', 'test'):
        raise ValueError(split)
    rng = random.Random(916 if split == 'dev' else 317)
    rows = []
    used = set()

    def emit(kind, keys, gold='', alias=False, extras=()):
        variants = [1] if split == 'dev' else [2, 3]
        words = [WORDS[k][rng.choice(variants) if alias else 0] for k in keys]
        words.extend(extras)
        rng.shuffle(words)
        canonical = tuple(sorted(words))
        if canonical in used:
            return
        used.add(canonical)
        rows.append(dict(id=f'{split}-{len(rows)+1:03}', kind=kind,
                         text='，'.join(words), gold=gold))

    for code, (_, _, keys, _) in CARDS.items():
        # 开发与测试的标准词组合互斥。两组口语别名也互斥。
        for size in [2, 3, 4]:
            for idx, pair in enumerate(combinations(keys, size)):
                if (idx % 3 == 0 or idx == 1 and size == 3) == (split == 'dev'):
                    emit('标准', pair, code)
                emit('改写', pair, code, True)
        for _ in range(12 if split == 'dev' else 24):
            n = rng.choice([2, 2, 3])
            pos = rng.sample(keys, n)
            distractor = rng.choice([k for k in WORDS if k not in keys])
            emit('噪声', pos+[distractor], code, True)
        for key in keys:
            emit('不足', key, alias=True)
        for k, other in CARDS.items():
            if code >= k:
                continue
            for _ in range(2 if split == 'dev' else 4):
                # 两个故障都提供至少两条特异信号，期望不作单一归因。
                left = rng.sample([x for x in keys if x not in other[2]], 2)
                right = rng.sample([x for x in other[2] if x not in keys], 2)
                emit('冲突', left + right, alias=True)
        for k in keys[:2]:
            emit('矛盾', keys[:3], alias=True, extras=['未见' + WORDS[k][0]])
    outside = OUTSIDE[:3] if split == 'dev' else OUTSIDE[3:]
    for n in (1, 2, 3):
        for terms in combinations(outside, n):
            emit('域外', '', extras=terms)
    return rows

