"""Run every point N times and compare. One run is an anecdote; counts are evidence.

    python -m spectrum.compare --trials 5            # all four points
    python -m spectrum.compare --trials 3 --stop-on-submit --points p1 p4

Each run is saved as a JSON line in runs/, so results can be re-analysed without
paying for them again.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import p1_parts, p2_framework, p3_harness_fw, p4_harness
from .common import ROOT

POINTS = {"p1": p1_parts.run, "p2": p2_framework.run, "p3": p3_harness_fw.run, "p4": p4_harness.run}

# Claude Haiku 5.5, USD per million tokens (prompts under 100K tokens). Cache reads cost
# ~10% of input. Cache *writes* cost ~1.25x input; we don't track them separately, so the
# estimate is slightly low for points that write to the cache (p3, p4).
PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.10, 0.01, 0.50


def estimate_cost(row) -> float:
    uncached = row["input_tokens"] - row["cached_input_tokens"]
    return (uncached * PRICE_IN + row["cached_input_tokens"] * PRICE_CACHED
            + row["output_tokens"] * PRICE_OUT) / 1e6


def run_trials(trials: int = 5, points=tuple(POINTS), stop_on_submit: bool = False,
               save: bool = True) -> pd.DataFrame:
    """Run each point `trials` times, sequentially. A failed run is recorded, not raised."""
    rows = []
    out = ROOT / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}{'-stop' if stop_on_submit else ''}.jsonl"
    for point in points:
        for trial in range(trials):
            t0 = time.time()
            try:
                row = POINTS[point](stop_on_submit=stop_on_submit).summary()
            except Exception as e:  # an API error or timeout is data too
                row = {"point": point, "error": f"{type(e).__name__}: {e}"[:300]}
            row.update(point=point, trial=trial, seconds=round(time.time() - t0, 1),
                       stop_on_submit=stop_on_submit)
            rows.append(row)
            print(f"{point} trial {trial}: correct={row.get('correct')} steps={row.get('steps')} "
                  f"({row['seconds']}s)", flush=True)
            if save:
                out.parent.mkdir(exist_ok=True)
                with open(out, "a") as f:
                    f.write(json.dumps(row) + "\n")
    df = pd.DataFrame(rows)
    if "input_tokens" in df:
        ok = df["input_tokens"].notna()
        df.loc[ok, "est_cost_usd"] = df[ok].apply(estimate_cost, axis=1)
    return df


def load_runs(pattern: str = "*.jsonl") -> pd.DataFrame:
    """Reload saved runs (all of them by default)."""
    files = sorted((ROOT / "runs").glob(pattern))
    df = pd.DataFrame([json.loads(l) for f in files for l in open(f)])
    if not df.empty and "input_tokens" in df:
        ok = df["input_tokens"].notna()
        df.loc[ok, "est_cost_usd"] = df[ok].apply(estimate_cost, axis=1)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per point: reliability counts and mean cost/effort."""
    g = df.groupby("point")
    return pd.DataFrame({
        "runs": g.size(),
        "submitted": g["submitted"].sum() if "submitted" in df else 0,
        "correct": g["correct"].sum() if "correct" in df else 0,
        "errors": g["error"].count() if "error" in df else 0,
        "steps": g["steps"].mean().round(1),
        "tool_calls": g["tool_calls"].mean().round(1),
        "input_tokens": g["input_tokens"].mean().round(0),
        "cached_input_tokens": g["cached_input_tokens"].mean().round(0),
        "output_tokens": g["output_tokens"].mean().round(0),
        "est_cost_usd": g["est_cost_usd"].mean().round(5),
        "seconds": g["seconds"].mean().round(1),
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--points", nargs="+", default=list(POINTS), choices=list(POINTS))
    ap.add_argument("--stop-on-submit", action="store_true")
    args = ap.parse_args()
    print(summarize(run_trials(args.trials, args.points, args.stop_on_submit)).to_string())
