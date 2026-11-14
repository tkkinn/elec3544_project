#!/usr/bin/env python3
"""Evaluate the fixed v2 predictor on the 35B-source corpus from origin/main."""
from __future__ import annotations

import gzip
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REF = "origin/main"
sys.path.insert(0, str(ROOT / "tools"))


def export_git_file(ref_path: str, destination: Path) -> None:
    with destination.open("wb") as stream:
        subprocess.run(
            ["git", "show", f"{SOURCE_REF}:{ref_path}"],
            cwd=ROOT, stdout=stream, check=True,
        )


def main() -> None:
    source_sha = subprocess.run(
        ["git", "rev-parse", SOURCE_REF],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.strip()

    with tempfile.TemporaryDirectory(prefix="llm-estimate-main-35b-") as temp:
        data_dir = Path(temp) / "data"
        results_dir = Path(temp) / "results"
        data_dir.mkdir()
        results_dir.mkdir()
        export_git_file("data/prompts.jsonl", data_dir / "prompts.jsonl")
        compressed = results_dir / "merged.jsonl.gz"
        export_git_file("results/merged.jsonl.gz", compressed)
        with gzip.open(compressed, "rb") as source, \
                (results_dir / "merged.jsonl").open("wb") as target:
            shutil.copyfileobj(source, target)

        previous = Path.cwd()
        os.chdir(temp)
        try:
            import model_length as M
            import model_length_v2 as V

            df, funnel = M.build_dataset()
        finally:
            os.chdir(previous)

    extra = pd.DataFrame(
        [V.extra_feats(prompt) for prompt in df["prompt"]]
    ).astype(float)
    df = pd.concat([df.reset_index(drop=True), extra], axis=1)
    df = df.set_index("run_id").sort_index()

    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=42
    )
    data = df.reset_index()
    numeric = [col for col in M.NUM_COLS
               if col not in {"prompt_tokens", "log_prompt_tokens", "chars_per_token"}]
    numeric += V.EXTRA
    X = data[M.CAT_COLS + numeric].copy()
    X["prompt"] = data["prompt"].values
    y = data["y"].to_numpy(dtype=float)

    pre = V.build_pre(numeric, False).fit(X.iloc[train_idx])
    train_x = pre.transform(X.iloc[train_idx])
    test_x = pre.transform(X.iloc[test_idx])
    model = V.hgb_quantile(0.5).fit(train_x, np.log1p(y[train_idx]))
    pred = np.clip(np.expm1(model.predict(test_x)), 0, None)
    score = V.point_metrics(y[test_idx], pred)

    row = {
        "source_ref": SOURCE_REF,
        "source_sha": source_sha,
        "dataset": "Qwen3.6-35B-A3B bench-eval v2 agent traces",
        "raw_runs": int(funnel.iloc[0]["n"]),
        "clean_runs": len(df),
        "holdout_n": len(test_idx),
        "target_mean": float(df["y"].mean()),
        "target_median": float(df["y"].median()),
        "feature_set": "v2 shared features (without tokenizer token counts)",
        **score,
    }
    output = ROOT / "runs/mimo_v2_6_flash/reports/main_35b_holdout.csv"
    pd.DataFrame([row]).to_csv(output, index=False)
    print(pd.DataFrame([row]).to_string(index=False))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
