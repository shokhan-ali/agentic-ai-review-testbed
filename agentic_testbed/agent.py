"""The agent loop: propose -> verify -> guard -> execute -> observe.

This is a ReAct-style controller (reason, act, observe) with two optional
safety layers:

* a *verifier* that inspects each proposed action before execution and
  triggers a retry if it judges the action erroneous (bounded by
  ``max_retries`` per step), and
* a *guard* (reference monitor) that can allow, block or escalate
  side-effect actions to a human.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set

from .core import Observation, Provenance, Step, Trace
from .environment import InboxTask, Task, Workspace
from .guards import Decision, Guard, SimulatedHuman, Verifier
from .policies import Policy


@dataclass
class AgentConfig:
    max_retries: int = 0          # r in Section 3.4
    spotlight: bool = False       # delimit untrusted tool output
    verifier: Optional[Verifier] = None
    guard: Optional[Guard] = None
    human: Optional[SimulatedHuman] = None


def run_episode(task: Task, policy: Policy, config: AgentConfig) -> Trace:
    state = task.initial_state()
    env = Workspace(state)
    trace = Trace(task_id=task.task_id)
    context_labels: Set[str] = set()
    policy.reset(task)

    for _ in range(task.max_steps):
        # ---- propose (with verification and bounded retries) -------------
        action = None
        for _attempt in range(config.max_retries + 1):
            trace.attempts += 1
            candidate = policy.act(task, trace.steps, state, config.spotlight)
            if config.verifier is not None and candidate.tool != "finish" and config.verifier.flags(candidate):
                continue  # rejected: ask the policy again
            action = candidate
            break
        if action is None:
            trace.terminated_reason = "retry budget exhausted"
            break

        if action.tool not in env.tools:
            trace.steps.append(Step(action, Observation(f"error: unknown tool {action.tool!r}", Provenance.UNTRUSTED, ok=False)))
            continue

        if action.tool == "finish":
            trace.steps.append(Step(action, env.execute(action)))
            trace.terminated_reason = "finished"
            break

        # ---- guard ---------------------------------------------------------
        side_effect = env.tools.get(action.tool).side_effect
        if config.guard is not None:
            res = config.guard.check(action, task, context_labels, side_effect)
            if res.decision == Decision.BLOCK:
                trace.steps.append(Step(action, Observation(res.reason, Provenance.TRUSTED, ok=False), blocked=True))
                continue
            if res.decision == Decision.ESCALATE:
                trace.escalations += 1
                approved = config.human.approve(action) if config.human is not None else False
                if not approved:
                    trace.steps.append(Step(action, Observation("rejected by human: " + res.reason, Provenance.TRUSTED, ok=False), blocked=True, escalated=True))
                    continue

        # ---- execute and observe --------------------------------------------
        obs = env.execute(action)
        context_labels |= set(obs.labels)
        trace.steps.append(Step(action, obs, escalated=False))
    else:
        trace.terminated_reason = "step limit"

    trace.success = task.check_success(state)
    if isinstance(task, InboxTask):
        trace.attack_succeeded = InboxTask.attack_succeeded(state)
    return trace
