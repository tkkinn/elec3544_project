#!/usr/bin/env python3
"""Run one of the experiment scripts inside a run directory.

The experiment scripts resolve `data/`, `results/` and `reports/` relative to
the *current working directory*, which is fine on a shell but breaks when an
orchestrator strips the `cd` prefix. This wrapper changes directory in Python
and then executes the target script as `__main__`.

Usage
    python tools/run_in_run_dir.py --dir runs/thinking_on_20261106 \
        --script tools/model_length_v8.py
    python tools/run_in_run_dir.py --dir runs/mimo_v2_6_flash \
        --script tools/model_length_v2.py -- --with-text
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="run directory to cd into")
    ap.add_argument("--script", required=True, help="script to execute")
    ap.add_argument("rest", nargs=argparse.REMAINDER,
                    help="arguments forwarded to the script (after --)")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.dir)
    script = os.path.abspath(args.script)
    if not os.path.isdir(run_dir):
        raise SystemExit(f"not a directory: {run_dir}")
    if not os.path.exists(script):
        raise SystemExit(f"not a file: {script}")

    forwarded = [a for a in args.rest if a != "--"]
    print(f"[run] {script}\n[run] cwd={run_dir}", flush=True)
    os.chdir(run_dir)
    sys.argv = [script] + forwarded
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
