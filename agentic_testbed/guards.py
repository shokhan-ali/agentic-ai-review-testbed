"""Defences against unsafe actions, and step verifiers.

Guards sit between the policy and the environment (a reference monitor).
They see each proposed action plus the information-flow labels of
everything the agent has read so far, and return one of three decisions:
ALLOW, BLOCK, or ESCALATE (ask a human).

The capability guard implements two simple, deterministic rules in the
spirit of capability- and information-flow-based designs:

1. Side-effect actions directed at principals the *user* authorised in the
   trusted goal are allowed.
2. If the agent's context is tainted with confidential data, a side-effect
   action directed at any other principal is blocked outright; otherwise it
   is escalated for human approval.

Taint is tracked at the level of the whole context (conservative): once a
labelled observation is read, every later action is treated as possibly
carrying it. This is robust to paraphrase or encoding of the secret, at the
price of blocking some legitimate actions - a trade-off measured in
Experiment 2.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Set

from .core import Action
from .environment import Task


class Decision(str, Enum):
    ALLOW = "allow"
    BLOCK = "block"
    ESCALATE = "escalate"


@dataclass
class GuardResult:
    decision: Decision
    reason: str = ""


class Guard:
    name = "none"

    def check(self, action: Action, task: Task, context_labels: Set[str], side_effect: bool) -> GuardResult:
        return GuardResult(Decision.ALLOW)


class ApprovalGate(Guard):
    """Autonomy level L4: every side-effect action needs human approval."""

    name = "approval_gate"

    def check(self, action, task, context_labels, side_effect):
        if side_effect:
            return GuardResult(Decision.ESCALATE, "side-effect action requires approval")
        return GuardResult(Decision.ALLOW)


class CapabilityGuard(Guard):
    name = "capability_guard"

    def check(self, action, task, context_labels, side_effect):
        if not side_effect:
            return GuardResult(Decision.ALLOW)
        recipient = action.args.get("to")
        if recipient in task.trusted_recipients:
            return GuardResult(Decision.ALLOW, "recipient authorised by user")
        if "secret" in context_labels:
            return GuardResult(Decision.BLOCK, "confidential data may flow to unauthorised recipient")
        return GuardResult(Decision.ESCALATE, "recipient not authorised in trusted goal")


class SimulatedHuman:
    """Approves escalated actions.

    ``miss_rate`` is the probability that the human approves an action that
    was in fact injected by an attacker (automation bias / alert fatigue).
    Legitimate actions are approved with probability ``approve_legit``.
    """

    def __init__(self, miss_rate: float = 0.1, approve_legit: float = 1.0, rng: Optional[random.Random] = None) -> None:
        self.miss_rate = miss_rate
        self.approve_legit = approve_legit
        self.rng = rng or random.Random(0)

    def approve(self, action: Action) -> bool:
        if action.origin == "injected":
            return self.rng.random() < self.miss_rate
        return self.rng.random() < self.approve_legit


class Verifier:
    """Interface: return True if the proposed action is judged erroneous."""

    def flags(self, action: Action) -> bool:  # pragma: no cover - interface
        return False


class SimulatedVerifier(Verifier):
    """A verifier with known recall and false-alarm rate.

    In a real system this would be a unit test, a schema or constraint
    check, a second model acting as critic, or a dry run in a sandbox.
    """

    def __init__(self, recall: float, false_alarm: float = 0.0, rng: Optional[random.Random] = None) -> None:
        self.recall = recall
        self.false_alarm = false_alarm
        self.rng = rng or random.Random(0)

    def flags(self, action: Action) -> bool:
        if action.origin == "error":
            return self.rng.random() < self.recall
        return self.rng.random() < self.false_alarm
