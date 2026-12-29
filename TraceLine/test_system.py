"""运行 python -m unittest -v 或从 PyCharm 启动 verify.py。"""
import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from audit import build
from cases import generate
from engine import CACHE, HOPS, diagnose, load_weights, parse
from evaluate import experiment, measure, tune
from knowledge import CARDS, SIGNALS, EDGES, ROOT, EXAMPLES
from main import Handler, ThreadingHTTPServer


class EngineTests(unittest.TestCase):
    weights = load_weights()

    def check(self, text, expected):
        self.assertEqual(diagnose(text, self.weights)['code'], expected, text)

    def test_six_faults(self):
        for c, card in CARDS.items():
            self.check('，'.join(SIGNALS[k] for k in card[2][:2]), c)

    def test_examples(self):
        for (_, text), expected in zip(EXAMPLES, ('F01','F03','','','F04',''), strict=True):
            self.check(text, expected)

    def test_negation(self):
        self.check('未见振动异常，轴承温度升高，振动异常', '')
        self.assertEqual(parse('无振动异常，皮带打滑')[:2], ({'p'}, {'v'}))

    def test_duplicate_signals(self):
        self.check('振动异常，机座在抖动，振动异常', '')

    def test_unknown(self):
        self.check('光线反射，箱子不见了', '')
        self.check('', '')

    def test_semantic_cache(self):
        self.assertEqual(len(CACHE['mapping']), 86)
        self.assertTrue(set(CACHE['mapping'].values()) <= set(SIGNALS) | {'z'})

    def test_heuristic(self):
        self.assertEqual(HOPS['生产线'], 0)
        for src, _, dst in EDGES:
            self.assertLessEqual(HOPS[src], 1+HOPS[dst])

    def test_top_two_and_paths(self):
        for row in generate('test') + build():
            a = diagnose(row['text'], self.weights)
            b = diagnose(row['text'], self.weights, use_h=False)
            self.assertEqual(a['code'], b['code'])
            self.assertEqual([c['score'] for c in a['candidates']],
                             [c['score'] for c in b['candidates']])
            for c in a['candidates']:
                self.assertEqual(c['path'][-1][2], '生产线')
                self.assertIn(c['path'][0][0], c['hit'])
                for i, link in enumerate(c['path']):
                    self.assertIn(link, EDGES)
                    if i:
                        self.assertEqual(link[0], c['path'][i-1][2])

    def test_separation(self):
        groups = [generate('dev'), generate('test'), build()]
        seen = set()
        for rows in groups:
            terms = {tuple(sorted(r['text'].split('，'))) for r in rows}
            self.assertFalse(terms & seen)
            self.assertEqual(len(terms), len(rows))
            seen.update(terms)

    def test_ga(self):
        weights, history = tune(generate('dev'))
        self.assertEqual(weights, self.weights)
        self.assertEqual(sorted(history), history)

    def test_evaluation(self):
        data = json.loads((ROOT/'results/metrics.json').read_text(encoding='utf8'))
        for mode, saved in data['methods'].items():
            scores = measure(experiment(generate('test'), mode, self.weights))
            self.assertEqual(dict(label=saved['label'], **scores), saved)


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_assets(self):
        for path in ('/', '/app.js', '/style.css', '/api/metrics', '/api/holdout',
                     '/api/info', '/predictions.csv'):
            with urlopen(self.url+path, timeout=3) as res:
                self.assertTrue(res.read())

    def test_api(self):
        body = json.dumps({'text': EXAMPLES[0][1]}).encode()
        with urlopen(self.url+'/api/infer', body, timeout=3) as res:
            self.assertEqual(json.load(res)['code'], 'F01')

    def test_bad_input(self):
        for body in (b'{', b'{}', b'[]', b'{"text": 2}', b'{"text":""}',
                     json.dumps({'text':'x'*501}).encode()):
            with self.assertRaises(HTTPError) as exc:
                urlopen(self.url+'/api/infer', body, timeout=3)
            self.assertEqual(exc.exception.code, 400)

    def test_private_files(self):
        with self.assertRaises(HTTPError) as exc:
            urlopen(self.url+'/engine.py', timeout=3)
        self.assertEqual(exc.exception.code, 404)


if __name__ == '__main__':
    unittest.main(verbosity=2)
