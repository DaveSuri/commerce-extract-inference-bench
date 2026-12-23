"""Smoke tests for Repo 2 interactive Inference Bench Web UI endpoints."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from src.ui.app import BenchUIHandler


def test_bench_ui_endpoints() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), BenchUIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health") as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["status"] == "ok"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/bench-matrix",
            data=json.dumps({"gpu_mem_util": 0.92, "prefix_caching": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            rows = json.loads(resp.read())
            assert len(rows) == 20
            assert all("output_tps" in r and "ttft_p95_ms" in r for r in rows)
    finally:
        server.shutdown()
        server.server_close()
