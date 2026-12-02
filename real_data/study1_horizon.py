"""Study 1 - reliability over task length, on METR's public time-horizon runs.

Data: METR eval-analysis-public, report time-horizon-1-1, data/raw/runs.jsonl
(real agent runs of 20 frontier models on HCAST, RE-Bench and SWAA tasks with
human completion times).

Analyses
  1a. Per-agent 50% and 80% time horizons from a weighted logistic regression of
      success on log2(human minutes) (METR's method: invsqrt task weights,
      negligible regularisation), with 95% CIs from a hierarchical bootstrap
      over task families and runs (1,000 replicates).
  1b. Trend of the 50% horizon against model release date (doubling time),
      with a bootstrap CI.
  1c. Functional-form test of the compounding-error model (Section 3.4). If a
      task of length t requires ~t independent steps, success follows
      P = c * exp(-lambda * t) (constant hazard). This is compared with METR's
      logistic-in-log-time model and with a Weibull generalisation
      P = c * exp(-(t / tau) ** kappa), where kappa = 1 recovers constant hazard
      and kappa < 1 means the per-minute failure hazard falls with task length.

Usage: python -m real_data.study1_horizon --data data/external --out results/real
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, spearmanr

RUNS = "metr/reports/time-horizon-1-1/data/raw/runs.jsonl"
DATES = "metr/data/external/release_dates.yaml"


# ---------------------------------------------------------------- loading ---
def load_runs(data_dir: str) -> pd.DataFrame:
    with open(os.path.join(data_dir, RUNS)) as f:
        df = pd.DataFrame(json.loads(line) for line in f)
    df = df[df["alias"] != "human"].copy()
    df["x"] = np.log2(df["human_minutes"].astype(float))
    df["y"] = df["score_binarized"].astype(float)
    df["w"] = df["invsqrt_task_weight"].astype(float)
    return df


def load_release_dates(data_dir: str) -> dict:
    dates = {}
    with open(os.path.join(data_dir, DATES)) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith("  ") and ":" in line:
                key, val = line.strip().rsplit(":", 1)
                try:
                    dates[key.strip()] = dt.date.fromisoformat(val.strip())
                except ValueError:
                    pass
    return dates


# --------------------------------------------------------------- logistic ---
def fit_logistic(x: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 50) -> np.ndarray:
    """Weighted logistic regression by Newton-Raphson (ridge 1e-8 for stability)."""
    X = np.column_stack([np.ones_like(x), x])
    w = w / w.sum() * len(w)
    beta = np.zeros(2)
    for _ in range(iters):
        p = expit(X @ beta)
        g = X.T @ (w * (y - p)) - 1e-8 * beta
        H = (X * (w * p * (1 - p))[:, None]).T @ X + 1e-8 * np.eye(2)
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def horizon(beta: np.ndarray, p: float) -> float:
    a, b = beta
    if b >= 0:
        return float("nan")
    return float(2 ** ((np.log(p / (1 - p)) - a) / b))


# ---------------------------------------------------------- functional form ---
def nll_logistic(theta, t, y):
    p = np.clip(expit(theta[0] + theta[1] * np.log2(t)), 1e-12, 1 - 1e-12)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def nll_exponential(theta, t, y):
    c, lam = expit(theta[0]), np.exp(theta[1])
    p = np.clip(c * np.exp(-lam * t), 1e-12, 1 - 1e-12)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def nll_weibull(theta, t, y):
    c, tau, kappa = expit(theta[0]), np.exp(theta[1]), np.exp(theta[2])
    p = np.clip(c * np.exp(-((t / tau) ** kappa)), 1e-12, 1 - 1e-12)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def best_fit(nll, starts, t, y):
    best = None
    for s in starts:
        r = minimize(nll, np.array(s, float), args=(t, y), method="Nelder-Mead",
                     options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    return best


def functional_form(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for agent, d in df.groupby("alias"):
        t, y = d["human_minutes"].to_numpy(float), d["y"].to_numpy(float)
        lg = best_fit(nll_logistic, [[2, -0.5], [0, -0.2], [4, -1]], t, y)
        ex = best_fit(nll_exponential, [[2, np.log(1 / 60)], [0, np.log(1 / 600)], [3, np.log(1 / 10)]], t, y)
        wb = best_fit(nll_weibull, [[2, np.log(60), 0], [2, np.log(600), np.log(0.5)], [3, np.log(30), np.log(0.3)]], t, y)
        aic = {"logistic_log_time": 2 * 2 + 2 * lg.fun, "constant_hazard": 2 * 2 + 2 * ex.fun, "weibull": 2 * 3 + 2 * wb.fun}
        best = min(aic, key=aic.get)
        # likelihood-ratio test of kappa = 1 (constant hazard nested in Weibull)
        lr = 2 * (ex.fun - wb.fun)
        rows.append({
            "agent": agent, "n_runs": len(d), "success_rate": round(y.mean(), 4),
            "aic_logistic_log_time": round(aic["logistic_log_time"], 1),
            "aic_constant_hazard": round(aic["constant_hazard"], 1),
            "aic_weibull": round(aic["weibull"], 1),
            "delta_aic_constant_vs_best": round(aic["constant_hazard"] - min(aic.values()), 1),
            "best_model": best,
            "weibull_kappa": round(float(np.exp(wb.x[2])), 3),
            "lr_stat_kappa_eq_1": round(float(lr), 1),
            "p_value_kappa_eq_1": float(f"{chi2.sf(max(lr, 0.0), 1):.3g}"),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- main ---
def run(data_dir: str, out_dir: str, n_boot: int = 1000, seed: int = 20261202) -> None:
    os.makedirs(out_dir, exist_ok=True)
    df = load_runs(data_dir)
    dates = load_release_dates(data_dir)
    rng = np.random.default_rng(seed)
    agents = sorted(df["alias"].unique())

    # 1a. horizons with hierarchical bootstrap (same resampled families for all agents)
    point, boots = {}, {a: [] for a in agents}
    for a in agents:
        d = df[df["alias"] == a]
        point[a] = fit_logistic(d["x"].to_numpy(), d["y"].to_numpy(), d["w"].to_numpy())
    fam_all = df["task_family"].unique()
    data = {}
    for a in agents:
        d = df[df["alias"] == a]
        X, Y, W = d["x"].to_numpy(), d["y"].to_numpy(), d["w"].to_numpy()
        groups = {f: np.asarray(ix) for f, ix in d.groupby("task_family").indices.items()}
        data[a] = (X, Y, W, groups)
    for b in range(n_boot):
        chosen = rng.choice(fam_all, size=len(fam_all), replace=True)
        for a in agents:
            X, Y, W, groups = data[a]
            idx = [rng.choice(groups[f], size=len(groups[f]), replace=True) for f in chosen if f in groups]
            ix = np.concatenate(idx)
            boots[a].append(fit_logistic(X[ix], Y[ix], W[ix]))
        if (b + 1) % 200 == 0:
            print(f"  bootstrap {b + 1}/{n_boot}")

    rows = []
    for a in agents:
        bb = np.array(boots[a])
        h50 = np.array([horizon(x, 0.5) for x in bb])
        h80 = np.array([horizon(x, 0.8) for x in bb])
        rel = dates.get(a) or dates.get(a.replace(" (Inspect)", ""))
        rows.append({
            "agent": a, "release_date": rel.isoformat() if rel else "",
            "n_runs": int((df["alias"] == a).sum()),
            "h50_minutes": round(horizon(point[a], 0.5), 2),
            "h50_ci_low": round(float(np.nanpercentile(h50, 2.5)), 2), "h50_ci_high": round(float(np.nanpercentile(h50, 97.5)), 2),
            "h80_minutes": round(horizon(point[a], 0.8), 2),
            "h80_ci_low": round(float(np.nanpercentile(h80, 2.5)), 2), "h80_ci_high": round(float(np.nanpercentile(h80, 97.5)), 2),
            "slope_per_doubling": round(float(point[a][1]), 4),
        })
    hz = pd.DataFrame(rows).sort_values("release_date")
    hz.to_csv(os.path.join(out_dir, "study1_horizons.csv"), index=False)

    # 1b. doubling time
    hz_ok = hz[hz["release_date"] != ""]
    yrs = np.array([(dt.date.fromisoformat(r) - dt.date(2023, 1, 1)).days / 365.25 for r in hz_ok["release_date"]])
    ag = list(hz_ok["agent"])
    def slope(vals):
        m = np.isfinite(vals) & (vals > 0)
        return np.polyfit(yrs[m], np.log2(vals[m]), 1)[0]
    s0 = slope(hz_ok["h50_minutes"].to_numpy(float))
    sb = []
    for b in range(n_boot):
        vals = np.array([horizon(boots[a][b], 0.5) for a in ag])
        sb.append(slope(vals))
    sb = np.array(sb)
    trend = pd.DataFrame([{
        "n_agents": len(ag), "first_release": hz_ok["release_date"].min(), "last_release": hz_ok["release_date"].max(),
        "doublings_per_year": round(float(s0), 3),
        "doubling_time_months": round(12 / s0, 2),
        "doubling_time_ci_low": round(12 / np.percentile(sb, 97.5), 2),
        "doubling_time_ci_high": round(12 / np.percentile(sb, 2.5), 2),
    }])
    trend.to_csv(os.path.join(out_dir, "study1_trend.csv"), index=False)

    # 1c. functional form
    ff = functional_form(df)
    rel = {r.agent: r.release_date for r in hz.itertuples()}
    ff["release_date"] = ff["agent"].map(rel)
    ff.to_csv(os.path.join(out_dir, "study1_functional_form.csv"), index=False)
    ok = ff[ff["release_date"] != ""]
    rho, pv = spearmanr(pd.to_datetime(ok["release_date"]).map(pd.Timestamp.toordinal), ok["weibull_kappa"])
    summary = pd.DataFrame([{
        "agents": len(ff),
        "constant_hazard_rejected_p<0.05": int((ff["p_value_kappa_eq_1"] < 0.05).sum()),
        "kappa_min": ff["weibull_kappa"].min(), "kappa_median": ff["weibull_kappa"].median(), "kappa_max": ff["weibull_kappa"].max(),
        "constant_hazard_best_by_aic": int((ff["best_model"] == "constant_hazard").sum()),
        "spearman_kappa_vs_release": round(float(rho), 3), "spearman_p": float(f"{pv:.3g}"),
    }])
    summary.to_csv(os.path.join(out_dir, "study1_functional_form_summary.csv"), index=False)
    print(summary.to_string(index=False))

    print(hz.to_string(index=False))
    print(trend.to_string(index=False))
    print(ff.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/external")
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    run(a.data, a.out, a.n_boot)
