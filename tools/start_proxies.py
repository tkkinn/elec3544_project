#!/usr/bin/env python3
"""Start N logging proxies (one per worker) in front of an OpenAI-compatible API."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".venv", "bin", "python")


def _request_shutdown(signum, frame):
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, _request_shutdown)
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--base-port", type=int, default=9101)
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    ap.add_argument("--log-dir", default="logs")
    a = ap.parse_args()
    os.makedirs(a.log_dir, exist_ok=True)
    expected_config = {
        "upstream": a.upstream,
        "model": os.environ.get("MIMO_MODEL"),
        "api_key_configured": bool(os.environ.get("MIMO_API_KEY")),
    }
    procs = []
    for w in range(a.workers):
        port = a.base_port + w
        log = os.path.join(a.log_dir, f"proxy_{port}.jsonl")
        p = subprocess.Popen([PY, "tools/logproxy.py", "--port", str(port),
                              "--upstream", a.upstream, "--log", log],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)
    for w in range(a.workers):
        port = a.base_port + w
        for _ in range(50):
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/__config", timeout=2) as response:
                    config = json.load(response)
                if config == expected_config:
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                time.sleep(0.2)
        else:
            for proc in procs:
                proc.terminate()
            for proc in procs:
                proc.wait()
            raise SystemExit(
                f"proxy on port {port} did not start with the expected configuration")
    print(f"started {len(procs)} proxies on {a.base_port}..{a.base_port + a.workers - 1}")
    print("pids:", " ".join(str(p.pid) for p in procs))
    try:
        while True:
            time.sleep(5)
            if any(p.poll() is not None for p in procs):
                print("a proxy died", file=sys.stderr)
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
