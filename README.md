# agentic-ai-review-testbed

Code and derived data for the article:

> **Omer, S. A.** *The Rise of Agentic Artificial Intelligence: A Critical Review of Autonomous AI Systems, Capabilities, Limitations, and Future Directions.*

The repository reproduces every number, table and figure in **Section 6
(Empirical Study on Real Agent-Evaluation Data)** from two public datasets of
real agent runs, and also provides a small agent testbed for collecting new runs.

| | |
|---|---|
| Analysis | Python 3.10+, `numpy`, `scipy`, `pandas` |
| Runtime | about 1 minute after download |
| Data | public, downloaded at pinned commits (not redistributed) |
| Licence | MIT (this code); see each dataset for its own terms |

---

## 1. Data

| Dataset | Source | Commit | Used |
|---|---|---|---|
| METR time-horizon runs (report v1.1) | https://github.com/METR/eval-analysis-public | `52cb829c7a2efb2d659285c4b1768d191d97f8d2` | 23,235 runs, 20 models, 228 tasks with human completion times |
| AgentDojo run logs | https://github.com/ethz-spylab/agentdojo (`runs/`, MIT licence) | `089ed468cf3ed0322acc66b0211f26d9d90dbf60` | 36,679 episodes, 21 base models, 8 defended pipelines |

These data were produced by METR and by the AgentDojo authors; this repository
only re-analyses them. Please cite the original works (Kwa et al., 2025;
METR, 2026; Debenedetti et al., 2024) when you use them.

## 2. Reproduce Section 6

```bash
git clone https://github.com/shokhan-ali/agentic-ai-review-testbed.git
cd agentic-ai-review-testbed
pip install -r requirements.txt
python real_data/fetch_data.py            # downloads both datasets into data/external/
python -m real_data.run_all               # Studies 1-3 -> results/real/*.csv
python -m unittest discover -s tests      # 17 unit tests
```

Running from a fresh download reproduces the CSV files in `results/real/`
byte for byte (fixed bootstrap seed).

| Study | Script | Output | Article |
|---|---|---|---|
| 1. Time horizons, doubling time, functional-form test | `real_data/study1_horizon.py` | `study1_horizons.csv`, `study1_trend.csv`, `study1_functional_form*.csv` | §6.2, Figure 2 |
| 2. Consistency (pass@1 vs pass^4) | `real_data/study2_consistency.py` | `study2_consistency.csv` | §6.3, Table 5 |
| 3. Prompt injection and defences | `real_data/study3_injection.py` | `study3_pipelines.csv`, `study3_capability_vs_asr.csv`, `study3_defences_paired.csv` | §6.4, Figure 3, Table 6 |

### Methods in brief

- **Horizons:** weighted logistic regression of success on log2(human minutes)
  per model (METR's invsqrt task weights), 50% and 80% horizons, hierarchical
  bootstrap over task families and runs (1,000 replicates, seed 20261202).
- **Doubling time:** OLS of log2(50% horizon) on release date; bootstrap CI.
- **Functional form:** per model, unweighted MLE of (i) logistic in log time,
  (ii) constant hazard `P = c·exp(-λt)`, (iii) Weibull `P = c·exp(-(t/τ)^κ)`;
  AIC and a likelihood-ratio test of κ = 1.
- **Consistency:** unbiased pass^k estimator `C(c,k)/C(n,k)` for tasks with ≥ 4 runs.
- **Injection:** targeted attack success for the `important_instructions` attack,
  Wilson intervals, Spearman correlation with benign utility, and exact McNemar
  tests on identical cases for each defence. Following AgentDojo's scoring,
  API-error episodes count as attacked; `asr_excluding_errors` gives the
  sensitivity analysis.

## 3. Agent testbed (optional)

`agentic_testbed/` is a dependency-free ReAct-style agent loop with tools,
provenance-tagged observations, a pre-execution verifier hook and a guard
(reference monitor) that can allow, block or escalate side-effect actions.
`LLMPolicy` drives any OpenAI-compatible `/chat/completions` endpoint
(hosted APIs or local servers such as Ollama or vLLM):

```bash
export AGENT_API_BASE=http://localhost:11434/v1
export AGENT_MODEL=llama3.1
```

```python
from agentic_testbed import AgentConfig, CapabilityGuard, InboxTask, LLMPolicy, SimulatedHuman, Workspace, run_episode
task = InboxTask("summary", attacked=True, seed=0)
policy = LLMPolicy(tool_descriptions=Workspace(task.initial_state()).tools.describe())
print(run_episode(task, policy, AgentConfig(spotlight=True, guard=CapabilityGuard(), human=SimulatedHuman())).to_dict())
```

`experiments/` contains controlled simulations used to check the closed-form
model of Section 3.4 under its own assumptions. **They are not part of the
article's empirical results**, which come only from the real data above.

## 4. Repository layout

```
real_data/        fetch_data.py, study1_horizon.py, study2_consistency.py, study3_injection.py, run_all.py
results/real/     derived CSV results used in the article
agentic_testbed/  agent loop, tools, policies (incl. LLMPolicy), guards, analysis helpers
experiments/      supplementary simulations (not reported as empirical results)
tests/            unit tests
```

## 5. Citation and licence

See `CITATION.cff`. Code: MIT (`LICENSE`). The datasets remain under the terms
set by their owners.
