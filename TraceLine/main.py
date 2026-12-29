"""PyCharm 中直接运行。浏览器只访问本机服务。"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
import webbrowser

from cases import SUPPORT
from engine import diagnose, load_weights
from knowledge import ROOT, CARDS, SIGNALS, EXAMPLES

STATIC = {
    '/': ('web/index.html', 'text/html; charset=utf-8'),
    '/app.js': ('web/app.js', 'text/javascript; charset=utf-8'),
    '/style.css': ('web/style.css', 'text/css; charset=utf-8'),
    '/api/metrics': ('results/metrics.json', 'application/json'),
    '/api/holdout': ('results/holdout.json', 'application/json'),
    '/predictions.csv': ('results/predictions.csv', 'text/csv; charset=utf-8')
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # 本机交互不记访问日志，保留测试摘要与运行地址。
        pass

    def send(self, body, mime, status=200):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def reply(self, data, status=200):
        self.send(json.dumps(data, ensure_ascii=False).encode(), 'application/json', status)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/api/info':
            self.reply(dict(cards=CARDS, signals=SIGNALS, examples=EXAMPLES, support=SUPPORT))
        elif path in STATIC:
            file, mime = STATIC[path]
            self.send((ROOT/file).read_bytes(), mime)
        else:
            self.reply({'error': '未找到资源'}, 404)

    def do_POST(self):
        if self.path != '/api/infer':
            self.reply({'error': '未找到接口'}, 404)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 8192:
                raise ValueError
            req = json.loads(self.rfile.read(length))
            text = req.get('text') if isinstance(req, dict) else None
            if not isinstance(text, str) or not text.strip() or len(text) > 500:
                raise ValueError
        except (ValueError, RecursionError):
            self.reply({'error': '请输入 1 至 500 个字符的观测记录。'}, 400)
            return
        self.reply(diagnose(text, load_weights()))


def main():
    parser = argparse.ArgumentParser(description='TraceLine 输送线故障推理')
    parser.add_argument('--port', type=int, default=5188)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError as exc:
        if exc.errno not in (13, 48, 98, 10013, 10048):
            raise
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    with server:
        url = f'http://127.0.0.1:{server.server_port}/'
        print('TraceLine 已启动', url, flush=True)
        print('运行环境为教学仿真。按 Ctrl+C 或在 PyCharm 中停止服务。', flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
