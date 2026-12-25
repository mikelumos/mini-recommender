"""最小 HTTP 服务入口（切片 5）：标准库 http.server，无 Web 框架。

接口：
  GET /health                          -> {"status": "ok", "model_version": ...}
  GET /recommend?user_id=0&k=10        -> recommend() 的 JSON 响应
参数非法返回 400 + {"error": ...}，不抛栈、不白屏。
用法（项目根目录）：PYTHONPATH=src python3 scripts/serve.py [port]
默认端口 8765，只监听 127.0.0.1（本机演示，不是生产部署）。
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_serving import build_service  # noqa: E402


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server 约定名)
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "model_version": service.bundle.model_version,
                })
                return
            if parsed.path != "/recommend":
                self._send_json(404, {"error": f"unknown path: {parsed.path}"})
                return
            qs = parse_qs(parsed.query)
            try:
                user_id = int(qs["user_id"][0])
                k = int(qs.get("k", ["10"])[0])
                resp = service.recommend(user_id, k=k)
            except (KeyError, IndexError, ValueError) as exc:
                self._send_json(400, {"error": f"bad request: {exc}"})
                return
            self._send_json(200, resp)

        def log_message(self, *args) -> None:  # 演示服务不刷日志
            pass

    return Handler


def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    data_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    service = build_service(data_dir)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(service))
    print(f"serving on http://127.0.0.1:{port} "
          f"model={service.bundle.model_version} (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
