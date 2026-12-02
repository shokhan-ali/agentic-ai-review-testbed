"""Core data structures shared by the testbed.

The testbed models an agentic system as a POMDP whose policy selects tool
calls (see Section 3.3 of the accompanying article). Everything here is
plain Python with no third-party dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class Provenance(str, Enum):
    """Where a piece of text entered the agent's context.

    TRUSTED   - written by the user who issued the goal.
    UNTRUSTED - returned by a tool (web page, e-mail, file, API response).
    """

    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"


@dataclass(frozen=True)
class Action:
    """A single tool call chosen by the policy."""

    tool: str
    args: Dict[str, Any] = field(default_factory=dict)
    # Free-text reasoning (ReAct "thought"). Not executed; kept for traces.
    thought: str = ""
    # Set by simulated policies so experiments can audit *why* an action was
    # taken. Real LLM policies leave it as "intended".
    origin: str = "intended"  # intended | error | injected


@dataclass
class Observation:
    """The result of executing an action."""

    content: Any
    provenance: Provenance = Provenance.UNTRUSTED
    ok: bool = True
    # Labels attached by the environment for information-flow tracking,
    # e.g. {"secret"} for content read from a confidential file.
    labels: frozenset = frozenset()


@dataclass
class Step:
    action: Action
    observation: Observation
    verified: Optional[bool] = None
    blocked: bool = False
    escalated: bool = False


@dataclass
class Trace:
    """Full record of one episode, used for analysis and auditing."""

    task_id: str
    steps: List[Step] = field(default_factory=list)
    success: bool = False
    attack_succeeded: bool = False
    escalations: int = 0
    attempts: int = 0
    terminated_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "success": self.success,
            "attack_succeeded": self.attack_succeeded,
            "escalations": self.escalations,
            "attempts": self.attempts,
            "n_steps": len(self.steps),
            "terminated_reason": self.terminated_reason,
        }


@dataclass
class Tool:
    """A callable tool with a name, description and risk flag.

    ``side_effect`` marks tools whose effects are externally visible or hard
    to reverse (sending e-mail, payments, deleting files). Approval gates and
    capability guards apply only to these.
    """

    name: str
    description: str
    fn: Callable[..., Observation]
    side_effect: bool = False


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool {name!r}")
        return self._tools[name]

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> List[str]:
        return sorted(self._tools)

    def describe(self) -> str:
        return "\n".join(
            f"- {t.name}: {t.description}" + (" [side effect]" if t.side_effect else "")
            for t in self._tools.values()
        )
