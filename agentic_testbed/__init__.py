"""agentic_testbed - a minimal, dependency-free testbed for studying
reliability and security of tool-using AI agents.

Accompanies the article "The Rise of Agentic Artificial Intelligence: A
Critical Review of Autonomous AI Systems, Capabilities, Limitations, and
Future Directions".
"""

from .agent import AgentConfig, run_episode
from .analysis import half_life_horizon, step_success, success_ceiling, task_success, wilson_interval
from .environment import InboxTask, PipelineTask, Workspace, WorkspaceState
from .guards import ApprovalGate, CapabilityGuard, Guard, SimulatedHuman, SimulatedVerifier
from .policies import LLMPolicy, SimulatedPolicy

__version__ = "1.0.0"

__all__ = [
    "AgentConfig",
    "ApprovalGate",
    "CapabilityGuard",
    "Guard",
    "InboxTask",
    "LLMPolicy",
    "PipelineTask",
    "SimulatedHuman",
    "SimulatedPolicy",
    "SimulatedVerifier",
    "Workspace",
    "WorkspaceState",
    "half_life_horizon",
    "run_episode",
    "step_success",
    "success_ceiling",
    "task_success",
    "wilson_interval",
]
