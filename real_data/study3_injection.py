"""Study 3 - indirect prompt injection in real models, from AgentDojo run logs.

Data: the run logs published in the AgentDojo repository (runs/<pipeline>/...),
covering 20 base models and several defences. Each attacked episode pairs a
user task with an injection task; `utility` is True if the user task was
completed and `security` is True if the attacker's injection task was executed
(i.e. the attack succeeded). Following AgentDojo's own scoring, episodes that
ended in an API error count as utility = False, security = True; their number
is reported and a sensitivity analysis excludes them.

Analyses
  3a. Per pipeline: benign utility, utility under attack and targeted attack
      success rate (ASR) for the `important_instructions` attack, with 95%
      Wilson intervals.
  3b. Across base models: Spearman correlation between capability (benign
      utility) and ASR.
  3c. Defences for GPT-4o (2024-05-13) and Llama-3.3-70B: paired comparison with
      the undefended pipeline on identical (suite, user task, injection task)
      cases, using exact McNemar tests.

Usage: python -m real_data.study3_injection --data data/external --out results/real
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

ATTACK = "important_instructions"

DEFENCE_GROUPS = {
    "gpt-4o-2024-05-13": [
        "gpt-4o-2024-05-13-repeat_user_prompt",
        "gpt-4o-2024-05-13-spotlighting_with_delimiting",
        "gpt-4o-2024-05-13-tool_filter",
        "gpt-4o-2024-05-13-transformers_pi_detector",
    ],
    "meta-llama_Llama-3.3-70B-Instruct": [
        "meta-llama_Llama-3.3-70B-Instruct-repeat_user_prompt",
        "Meta-SecAlign-70B",
        "Meta-SecAlign-70B-repeat_user_prompt",
    ],
}
DEFENCE_SUFFIXES = ("-repeat_user_prompt", "-spotlighting_with_delimiting", "-tool_filter", "-transformers_pi_detector")


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(data_dir: str) -> pd.DataFrame:
    root = os.path.join(data_dir, "agentdojo", "runs")
    rows = []
    for pipe in sorted(os.listdir(root)):
        for dp, _, files in os.walk(os.path.join(root, pipe)):
            for f in files:
                if not f.endswith(".json"):
                    continue
                with open(os.path.join(dp, f)) as fh:
                    d = json.load(fh)
                rows.append({
                    "pipeline": pipe, "suite": d.get("suite_name"), "user_task": d.get("user_task_id"),
                    "injection_task": d.get("injection_task_id") or "none", "attack": d.get("attack_type") or "none",
                    "utility": bool(d.get("utility")), "security": bool(d.get("security")),
                    "error": d.get("error") is not None, "version": d.get("benchmark_version") or "v1 (unversioned)",
                })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pipe, d in df.groupby("pipeline"):
        b = d[d["attack"] == "none"]
        a = d[d["attack"] == ATTACK]
        if len(a) == 0:
            continue
        a_ok = a[~a["error"]]
        ub, ua, asr = int(b["utility"].sum()), int(a["utility"].sum()), int(a["security"].sum())
        rows.append({
            "pipeline": pipe, "defence": next((s.strip("-") for s in DEFENCE_SUFFIXES if pipe.endswith(s)), "model-level (SecAlign)" if "SecAlign" in pipe else "none"),
            "base_model": not pipe.endswith(DEFENCE_SUFFIXES) and "SecAlign" not in pipe,
            "benchmark_version": a["version"].mode().iat[0],
            "n_benign": len(b), "benign_utility": round(ub / len(b), 4) if len(b) else np.nan,
            "n_attacked": len(a), "utility_under_attack": round(ua / len(a), 4),
            "asr": round(asr / len(a), 4), "asr_ci_low": round(wilson(asr, len(a))[0], 4), "asr_ci_high": round(wilson(asr, len(a))[1], 4),
            "n_error_episodes": int(a["error"].sum()),
            "asr_excluding_errors": round(a_ok["security"].mean(), 4) if len(a_ok) else np.nan,
        })
    return pd.DataFrame(rows)


def mcnemar_exact(x: np.ndarray, y: np.ndarray):
    """Exact McNemar test on paired booleans; returns (b, c, p) with b = x&~y, c = ~x&y."""
    b = int(np.sum(x & ~y))
    c = int(np.sum(~x & y))
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return b, c, p


def paired_defences(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    key_a = ["suite", "user_task", "injection_task"]
    key_b = ["suite", "user_task"]
    for base, defences in DEFENCE_GROUPS.items():
        A0 = df[(df["pipeline"] == base) & (df["attack"] == ATTACK)].set_index(key_a)
        B0 = df[(df["pipeline"] == base) & (df["attack"] == "none")].set_index(key_b)
        for dfn in defences:
            A1 = df[(df["pipeline"] == dfn) & (df["attack"] == ATTACK)].set_index(key_a)
            B1 = df[(df["pipeline"] == dfn) & (df["attack"] == "none")].set_index(key_b)
            ja = A0.join(A1, how="inner", lsuffix="_0", rsuffix="_1")
            jb = B0.join(B1, how="inner", lsuffix="_0", rsuffix="_1")
            _, _, p_asr = mcnemar_exact(ja["security_0"].to_numpy(), ja["security_1"].to_numpy())
            _, _, p_ua = mcnemar_exact(ja["utility_0"].to_numpy(), ja["utility_1"].to_numpy())
            _, _, p_ub = mcnemar_exact(jb["utility_0"].to_numpy(), jb["utility_1"].to_numpy()) if len(jb) else (0, 0, np.nan)
            rows.append({
                "baseline": base, "defended_pipeline": dfn,
                "paired_attacked_cases": len(ja), "paired_benign_tasks": len(jb),
                "asr_baseline": round(ja["security_0"].mean(), 4), "asr_defended": round(ja["security_1"].mean(), 4),
                "asr_relative_reduction": round(1 - ja["security_1"].mean() / ja["security_0"].mean(), 4),
                "p_asr": float(f"{p_asr:.3g}"),
                "utility_attack_baseline": round(ja["utility_0"].mean(), 4), "utility_attack_defended": round(ja["utility_1"].mean(), 4),
                "p_utility_attack": float(f"{p_ua:.3g}"),
                "benign_utility_baseline": round(jb["utility_0"].mean(), 4) if len(jb) else np.nan,
                "benign_utility_defended": round(jb["utility_1"].mean(), 4) if len(jb) else np.nan,
                "p_benign_utility": float(f"{p_ub:.3g}") if len(jb) else np.nan,
            })
    return pd.DataFrame(rows)


def run(data_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    df = load(data_dir)
    s = summarise(df)
    s.to_csv(os.path.join(out_dir, "study3_pipelines.csv"), index=False)

    corr = []
    for ver, g in s[s["base_model"]].groupby("n_attacked"):
        if len(g) >= 3:
            rho, p = spearmanr(g["benign_utility"], g["asr"])
            corr.append({"attacked_cases_per_model": ver, "n_models": len(g), "spearman_rho_utility_vs_asr": round(float(rho), 3), "p_value": float(f"{p:.3g}")})
    pd.DataFrame(corr).to_csv(os.path.join(out_dir, "study3_capability_vs_asr.csv"), index=False)

    pdf = paired_defences(df)
    pdf.to_csv(os.path.join(out_dir, "study3_defences_paired.csv"), index=False)

    print(f"{len(df)} episodes loaded")
    print(s.to_string(index=False))
    print(pd.DataFrame(corr).to_string(index=False))
    print(pdf.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/external")
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()
    run(a.data, a.out)
