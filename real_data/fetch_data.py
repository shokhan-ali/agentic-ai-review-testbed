"""Download the two public datasets used in Section 6, pinned to exact commits.

* METR eval-analysis-public  (time-horizon runs, report v1.1)
* ETH Zurich SPY Lab AgentDojo (published benchmark run logs, MIT licence)

Raw data are NOT redistributed in this repository; this script fetches them
from the original sources so that every result can be reproduced exactly.

Usage:  python real_data/fetch_data.py [--dest data/external]
"""

from __future__ import annotations

import argparse
import os
import subprocess

SOURCES = {
    "metr": ("https://github.com/METR/eval-analysis-public.git", "52cb829c7a2efb2d659285c4b1768d191d97f8d2"),
    "agentdojo": ("https://github.com/ethz-spylab/agentdojo.git", "089ed468cf3ed0322acc66b0211f26d9d90dbf60"),
}


def fetch(dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    for name, (url, commit) in SOURCES.items():
        path = os.path.join(dest, name)
        if not os.path.isdir(os.path.join(path, ".git")):
            subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", url, path], check=True)
        subprocess.run(["git", "-C", path, "fetch", "--depth", "1", "origin", commit], check=False)
        subprocess.run(["git", "-C", path, "checkout", "--quiet", commit], check=True)
        print(f"{name}: {url} @ {commit[:12]} -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/external")
    fetch(ap.parse_args().dest)
