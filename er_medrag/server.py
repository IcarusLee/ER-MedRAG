import json
import logging
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .data import INDEX, examples, parse_question
from .extractor import Extractor
from .respondent import Respondent
from .training import model_path

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


class Handler(BaseHTTPRequestHandler):
    def send_payload(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, body):
        self.send_payload(status, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                          "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/api/examples":
            self.send_json(200, self.server.demo_examples)
        elif self.path in ASSETS:
            name, content_type = ASSETS[self.path]
            self.send_payload(200, (STATIC / name).read_bytes(), content_type)
        else:
            self.send_json(404, {"error": "页面不存在。"})

    def do_POST(self):
        if self.path not in {"/api/extract", "/api/answer"}:
            self.send_json(404, {"error": "接口不存在。"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 100_000:
                raise ValueError("请求为空或过大。")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("请求格式错误。")
            question = parse_question(body.get("text"))
            if self.path == "/api/extract":
                triplet_limit = self.server.demo_triplet_limits.get(question.text)
                result = self.server.extractor.extract(question, triplet_limit=triplet_limit)
            else:
                triplets = body.get("triplets")
                if not isinstance(triplets, list) or len(triplets) > 12:
                    raise ValueError("三元组格式错误，请重新查询。")
                result = self.server.respondent.answer(question, triplets)
            self.send_json(200, result)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(400, {"error": "请求格式错误。"})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            logging.exception("处理 %s 失败", self.path)
            stage = "抽取" if self.path == "/api/extract" else "答题"
            self.send_json(500, {"error": f"本地{stage}失败，请查看服务终端。"})


def serve(port):
    if not INDEX.is_file():
        raise FileNotFoundError("找不到检索索引，请先运行 prepare。")
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print("正在加载本地抽取器和答题器…", flush=True)
        weights = model_path()
        server.extractor = Extractor(weights)
        server.respondent = Respondent(weights)
        server.demo_examples = examples()
        server.demo_triplet_limits = {
            parse_question(case["text"]).text: case["triplet_limit"]
            for case in server.demo_examples if "triplet_limit" in case
        }
        print(f"打开 http://127.0.0.1:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
