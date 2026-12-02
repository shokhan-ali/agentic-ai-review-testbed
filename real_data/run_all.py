"""Reproduce every number, table and figure in Section 6 of the article.

    python real_data/fetch_data.py          # once: download the public data at pinned commits
    python -m real_data.run_all             # run Studies 1-3 (about one minute)
"""

from __future__ import annotations

import argparse

from real_data import study1_horizon, study2_consistency, study3_injection

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/external")
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    study1_horizon.run(a.data, a.out, a.n_boot)
    study2_consistency.run(a.data, a.out)
    study3_injection.run(a.data, a.out)
    print(f"All results written to {a.out}/")
