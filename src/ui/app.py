"""Zero-dependency interactive Web UI for Inference Benchmarking & Pareto Analysis.

Run with:
    python -m src.ui.app --port 7861
"""

from __future__ import annotations

import argparse
import asyncio
import json
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from src.bench.load_gen import load_prompts, run_live_benchmark, run_mock_benchmark
from src.bench.metrics import summarize_traces

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Inference Bench — vLLM / SGLang / Quantization Dashboard</title>
  <style>
    :root {
      --bg: #0b0f19; --card: #131a2a; --border: #232f4b; --text: #e2e8f0;
      --muted: #94a3b8; --accent: #3b82f6; --accent2: #10b981; --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 18px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #0f1524; }
    header h1 { margin: 0; font-size: 18px; font-weight: 600; }
    header span { font-size: 12px; color: var(--muted); }
    main { max-width: 1220px; margin: 22px auto; padding: 0 20px; display: flex; flex-direction: column; gap: 20px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    h2 { margin: 0 0 12px; font-size: 15px; color: #f8fafc; }
    .controls { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }
    label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 5px; }
    input, select {
      width: 100%; background: #0b0f19; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 9px; font-size: 13px;
    }
    .row { display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap; }
    button {
      background: var(--accent); color: white; border: none; border-radius: 8px;
      padding: 10px 16px; font-size: 13px; font-weight: 600; cursor: pointer;
    }
    button.secondary { background: #1e293b; border: 1px solid var(--border); }
    button:disabled { opacity: 0.5; cursor: wait; }
    .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
    @media (max-width: 900px) { .grid2 { grid-template-columns: 1fr; } }
    svg { width: 100%; height: 280px; background: #0b0f19; border: 1px solid var(--border); border-radius: 8px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-size: 12px; }
    .badge { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: rgba(16,185,129,0.15); color: var(--accent2); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Inference Bench — vLLM, SGLang &amp; Quantization Dashboard</h1>
      <span>TTFT (P50/P95/P99) • ITL • Output TPS • KV-Cache Tuning • Quality-vs-Throughput Pareto</span>
    </div>
    <span class="badge">Serving Studio</span>
  </header>

  <main>
    <div class="card">
      <h2>Benchmark Configuration</h2>
      <div class="controls">
        <div>
          <label>Mode</label>
          <select id="mode">
            <option value="mock">Simulate Full Matrix (No GPU required)</option>
            <option value="live">Live OpenAI-Compatible Server</option>
          </select>
        </div>
        <div>
          <label>Engine</label>
          <select id="engine">
            <option value="vllm">vLLM (PagedAttention)</option>
            <option value="sglang">SGLang (RadixAttention)</option>
            <option value="llamacpp">llama.cpp (GGUF)</option>
          </select>
        </div>
        <div>
          <label>Quantization</label>
          <select id="quant">
            <option value="bf16">BF16 (Baseline)</option>
            <option value="fp8">FP8 (W8A8)</option>
            <option value="awq-4bit">AWQ (4-bit Marlin)</option>
            <option value="gguf-q4km">GGUF (Q4_K_M)</option>
          </select>
        </div>
        <div>
          <label>KV-Cache GPU Mem Util</label>
          <select id="mem">
            <option value="0.92">0.92 (High Batching)</option>
            <option value="0.80">0.80 (Conservative)</option>
          </select>
        </div>
        <div>
          <label>Prefix Caching</label>
          <select id="cache">
            <option value="true">Enabled</option>
            <option value="false">Disabled</option>
          </select>
        </div>
        <div>
          <label>Live Server Base URL</label>
          <input id="base-url" value="http://localhost:8000/v1" />
        </div>
      </div>
      <div class="row">
        <button onclick="runFullMatrix()" id="matrix-btn">Run Full Quantization Matrix (BF16 → FP8 → AWQ → GGUF)</button>
        <button class="secondary" onclick="runSingleConfig()" id="single-btn">Run Selected Config Only</button>
      </div>
    </div>

    <div class="grid2">
      <div class="card">
        <h2>Quality vs. Throughput Pareto Curve (Concurrency = 32)</h2>
        <svg id="pareto-svg" viewBox="0 0 540 280"></svg>
      </div>
      <div class="card">
        <h2>Concurrency Scaling (Output TPS across 1, 8, 32, 64)</h2>
        <svg id="conc-svg" viewBox="0 0 540 280"></svg>
      </div>
    </div>

    <div class="card">
      <h2>Benchmark Results</h2>
      <table>
        <thead>
          <tr>
            <th>Engine</th>
            <th>Quant</th>
            <th>Conc</th>
            <th>KV Util</th>
            <th>Prefix Cache</th>
            <th>TTFT P50 / P95 / P99 (ms)</th>
            <th>ITL P50 (ms)</th>
            <th>Output TPS</th>
            <th>Req/s</th>
          </tr>
        </thead>
        <tbody id="results-tbody">
          <tr><td colspan="9" style="color:var(--muted);">Click "Run Full Quantization Matrix" to view interactive charts and latency metrics.</td></tr>
        </tbody>
      </table>
    </div>
  </main>

  <script>
    const QUAL_MAP = { 'bf16': 93.4, 'fp8': 92.8, 'awq-4bit': 91.6, 'gguf-q4km': 90.2 };
    const COLORS = { 'bf16': '#94a3b8', 'fp8': '#3b82f6', 'awq-4bit': '#10b981', 'gguf-q4km': '#f59e0b' };

    async function runFullMatrix() {
      const btn = document.getElementById('matrix-btn');
      btn.disabled = true;
      try {
        const res = await fetch('/api/bench-matrix', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            gpu_mem_util: parseFloat(document.getElementById('mem').value),
            prefix_caching: document.getElementById('cache').value === 'true'
          })
        });
        const rows = await res.json();
        renderAll(rows);
      } finally {
        btn.disabled = false;
      }
    }

    async function runSingleConfig() {
      const btn = document.getElementById('single-btn');
      btn.disabled = true;
      try {
        const res = await fetch('/api/bench-single', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            mode: document.getElementById('mode').value,
            engine: document.getElementById('engine').value,
            quantization: document.getElementById('quant').value,
            gpu_mem_util: parseFloat(document.getElementById('mem').value),
            prefix_caching: document.getElementById('cache').value === 'true',
            base_url: document.getElementById('base-url').value
          })
        });
        const rows = await res.json();
        renderAll(rows);
      } finally {
        btn.disabled = false;
      }
    }

    function renderAll(rows) {
      renderTable(rows);
      renderPareto(rows);
      renderConcurrency(rows);
    }

    function renderTable(rows) {
      document.getElementById('results-tbody').innerHTML = rows.map(r => `
        <tr>
          <td><strong>${r.engine}</strong></td>
          <td>${r.quantization}</td>
          <td>${r.concurrency}</td>
          <td>${r.gpu_mem_util}</td>
          <td>${r.prefix_caching ? 'on' : 'off'}</td>
          <td>${r.ttft_p50_ms} / ${r.ttft_p95_ms} / ${r.ttft_p99_ms}</td>
          <td>${r.itl_p50_ms}</td>
          <td><strong>${r.output_tps}</strong></td>
          <td>${r.req_per_sec}</td>
        </tr>
      `).join('');
    }

    function renderPareto(rows) {
      const svg = document.getElementById('pareto-svg');
      const pts = rows.filter(r => r.concurrency === 32);
      if (!pts.length) { svg.innerHTML = ''; return; }
      const maxTps = Math.max(...pts.map(p => p.output_tps), 1) * 1.15;
      const minQ = 88, maxQ = 95;
      const padL = 48, padB = 34, w = 540 - padL - 20, h = 280 - padB - 24;

      const coords = pts.map(p => {
        const q = QUAL_MAP[p.quantization] || 91.0;
        const x = padL + (p.output_tps / maxTps) * w;
        const y = 24 + h - ((q - minQ) / (maxQ - minQ)) * h;
        return { x, y, q, p };
      }).sort((a, b) => a.x - b.x);

      let html = `<line x1="${padL}" y1="24" x2="${padL}" y2="${24+h}" stroke="#334155"/>`
               + `<line x1="${padL}" y1="${24+h}" x2="${padL+w}" y2="${24+h}" stroke="#334155"/>`
               + `<polyline fill="none" stroke="#3b82f6" stroke-width="2" stroke-dasharray="4 3" points="${coords.map(c => `${c.x},${c.y}`).join(' ')}"/>`;

      coords.forEach(c => {
        const col = COLORS[c.p.quantization] || '#3b82f6';
        html += `<circle cx="${c.x}" cy="${c.y}" r="6" fill="${col}"/>`
              + `<text x="${c.x}" y="${c.y - 10}" fill="#e2e8f0" font-size="10" text-anchor="middle">${c.p.quantization} (${c.q}% / ${c.p.output_tps} tps)</text>`;
      });
      html += `<text x="${padL + w/2}" y="270" fill="#94a3b8" font-size="11" text-anchor="middle">Output Throughput (Tokens/sec)</text>`
            + `<text x="14" y="${24+h/2}" fill="#94a3b8" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${24+h/2})">Exact Match %</text>`;
      svg.innerHTML = html;
    }

    function renderConcurrency(rows) {
      const svg = document.getElementById('conc-svg');
      const maxTps = Math.max(...rows.map(r => r.output_tps), 1) * 1.15;
      const padL = 48, padB = 34, w = 540 - padL - 20, h = 280 - padB - 24;
      const groups = {};
      rows.forEach(r => {
        const k = r.engine + ':' + r.quantization;
        (groups[k] = groups[k] || []).push(r);
      });

      let html = `<line x1="${padL}" y1="24" x2="${padL}" y2="${24+h}" stroke="#334155"/>`
               + `<line x1="${padL}" y1="${24+h}" x2="${padL+w}" y2="${24+h}" stroke="#334155"/>`;

      Object.entries(groups).forEach(([k, grp], idx) => {
        grp.sort((a, b) => a.concurrency - b.concurrency);
        const col = COLORS[grp[0].quantization] || '#3b82f6';
        const pts = grp.map(r => {
          const x = padL + (Math.log2(r.concurrency) / 6) * w;
          const y = 24 + h - (r.output_tps / maxTps) * h;
          return `${x},${y}`;
        });
        html += `<polyline fill="none" stroke="${col}" stroke-width="2.2" points="${pts.join(' ')}"/>`;
        pts.forEach((pt, i) => {
          const [x, y] = pt.split(',');
          html += `<circle cx="${x}" cy="${y}" r="4" fill="${col}"/>`;
          if (i === pts.length - 1) {
            html += `<text x="${parseFloat(x)-6}" y="${parseFloat(y)-8}" fill="${col}" font-size="10" text-anchor="end">${k}</text>`;
          }
        });
      });
      html += `<text x="${padL + w/2}" y="270" fill="#94a3b8" font-size="11" text-anchor="middle">Concurrency (1 → 8 → 32 → 64)</text>`;
      svg.innerHTML = html;
    }

    // Auto-run matrix on load so dashboard is immediately populated
    runFullMatrix();
  </script>
</body>
</html>
"""


class BenchUIHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/health":
            self._send_json({"status": "ok"})
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/api/bench-matrix":
            mem = float(req.get("gpu_mem_util", 0.92))
            cache = bool(req.get("prefix_caching", True))
            rows = []
            for engine, quant in [("vllm", "bf16"), ("vllm", "fp8"), ("vllm", "awq-4bit"), ("llamacpp", "gguf-q4km"), ("sglang", "fp8")]:
                for conc in [1, 8, 32, 64]:
                    traces, wall = run_mock_benchmark(engine, quant, conc, num_requests=48, gpu_mem_util=mem, prefix_caching=cache)
                    rows.append(summarize_traces(traces, wall, engine, quant, conc, mem, cache))
            self._send_json(rows)
            return

        if self.path == "/api/bench-single":
            mode = req.get("mode", "mock")
            engine = req.get("engine", "vllm")
            quant = req.get("quantization", "fp8")
            mem = float(req.get("gpu_mem_util", 0.92))
            cache = bool(req.get("prefix_caching", True))
            base_url = req.get("base_url", "http://localhost:8000/v1")

            rows = []
            prompts = load_prompts(None, 32)
            for conc in [1, 8, 32, 64]:
                if mode == "mock":
                    traces, wall = run_mock_benchmark(engine, quant, conc, num_requests=32, gpu_mem_util=mem, prefix_caching=cache)
                else:
                    traces, wall = asyncio.run(run_live_benchmark(base_url, "qwen2.5-7b-sft-dpo", prompts, conc, 32, 256, 0.0))
                rows.append(summarize_traces(traces, wall, engine, quant, conc, mem, cache))
            self._send_json(rows)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Inference Bench Studio Web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), BenchUIHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Inference Bench Studio running at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
