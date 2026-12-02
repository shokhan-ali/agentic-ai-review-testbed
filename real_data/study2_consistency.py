"""Study 2 - consistency across repeated runs (pass@1 versus pass^k).

Data: METR time-horizon-1-1 runs (several independent runs per agent and task).

For every agent and every task with at least K runs, the unbiased estimator of
the probability that K independent runs ALL succeed is C(c, K) / C(n, K), where
c of n runs succeeded (the pass^k metric of Yao et al., 2025). Averaging over
tasks gives pass^K; averaging c/n gives pass@1. The gap between the two is
the reliability lost to inconsistency.

Usage: python -m real_data.study2_consistency --data data/external --out results/real
"""

from __future__ import annotations

import argparse
import os
from math import comb

import numpy as np
import pandas as pd

from real_data.study1_horizon import load_runs

K = 4


def run(data_dir: str, out_dir: str, k: int = K) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    df = load_runs(data_dir)
    rows = []
    for agent, d in df.groupby("alias"):
        g = d.groupby("task_id")["y"].agg(["sum", "count"])
        g = g[g["count"] >= k]
        c, n = g["sum"].astype(int).to_numpy(), g["count"].astype(int).to_numpy()
        pass1 = float(np.mean(c / n))
        passk = float(np.mean([comb(ci, k) / comb(ni, k) for ci, ni in zip(c, n)]))
        rows.append({
            "agent": agent, "tasks_with_k_runs": len(g),
            "pass_at_1": round(pass1, 4), f"pass_hat_{k}": round(passk, 4),
            "relative_loss": round(1 - passk / pass1, 4) if pass1 > 0 else float("nan"),
            "share_tasks_never_solved": round(float(np.mean(c == 0)), 4),
            "share_tasks_always_solved": round(float(np.mean(c == n)), 4),
            "share_tasks_inconsistent": round(float(np.mean((c > 0) & (c < n))), 4),
        })
    out = pd.DataFrame(rows).sort_values("pass_at_1")
    out.to_csv(os.path.join(out_dir, "study2_consistency.csv"), index=False)
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/external")
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--k", type=int, default=K)
    a = ap.parse_args()
    run(a.data, a.out, a.k)
