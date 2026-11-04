#!/usr/bin/env python3
"""Start N logging proxies (one per worker) in front of vLLM."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request

PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".venv", "bin", "python")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--base-port", type=int, default=9101)
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    ap.add_argument("--log-dir", default="logs")
    a = ap.parse_args()
    os.makedirs(a.log_dir, exist_ok=True)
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
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                break
            except Exception:
                time.sleep(0.2)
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
