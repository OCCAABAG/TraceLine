"""用本地 Ollama 做无标签的短语归一化。只缓存模型真实返回的选项。"""
import argparse
import json
import random
from urllib.request import Request, urlopen

from knowledge import ROOT, SIGNALS, WORDS, OUTSIDE, AUDIT

MODEL = 'qwen3-vl:2b-instruct'
OPTIONS = dict(SIGNALS, z='上述均不符合')
PROMPT = ('从候选中选出与记录含义最接近的一个传感器现象。区分电机、轴承和联轴器。'
          '不要推断原因，若无对应项选z。只输出小写代码。\n' +
          '\n'.join(f'{k} {v}' for k, v in OPTIONS.items()) + '\n记录：')


def encode(text):
    data = dict(model=MODEL, stream=False, options={'temperature': 0, 'seed': 17},
                messages=[{'role': 'user', 'content': PROMPT + text}],
                format={'type': 'object', 'properties': {
                    'code': {'type': 'string', 'enum': list(OPTIONS)}}, 'required': ['code']})
    req = Request('http://127.0.0.1:11434/api/chat', json.dumps(data).encode(),
                  {'Content-Type': 'application/json'})
    with urlopen(req, timeout=150) as response:
        message = json.load(response)['message']
    return json.loads(message['content'])['code']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, default='semantic.new.json')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    dest = ROOT / 'data' / args.out
    phrases = [v for row in WORDS.values() for v in row[1:]] + list(OUTSIDE)
    if args.audit:
        phrases = list(AUDIT.values())
    random.Random(17).shuffle(phrases)
    result = {}
    for phrase in phrases:
        result[phrase] = encode(phrase)
        print(phrase, result[phrase], OPTIONS[result[phrase]], flush=True)
    dest.write_text(json.dumps(dict(model=MODEL, mapping=result), ensure_ascii=False,
                               indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
