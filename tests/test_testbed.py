import json
import math
import random
import unittest

from agentic_testbed import (
    AgentConfig,
    ApprovalGate,
    CapabilityGuard,
    InboxTask,
    LLMPolicy,
    PipelineTask,
    SimulatedHuman,
    SimulatedPolicy,
    SimulatedVerifier,
    half_life_horizon,
    run_episode,
    step_success,
    task_success,
    wilson_interval,
)


class AnalyticModel(unittest.TestCase):
    def test_no_verifier_reduces_to_geometric(self):
        self.assertAlmostEqual(task_success(20, 0.05), 0.95 ** 20)

    def test_verifier_helps_and_has_ceiling(self):
        s0 = step_success(0.1)
        s3 = step_success(0.1, recall=0.9, retries=3)
        s_inf = step_success(0.1, recall=0.9, retries=200)
        self.assertGreater(s3, s0)
        self.assertAlmostEqual(s_inf, 0.9 / (1 - 0.09), places=9)

    def test_half_life(self):
        self.assertAlmostEqual(half_life_horizon(0.05), math.log(0.5) / math.log(0.95))
        self.assertEqual(half_life_horizon(0.0), math.inf)

    def test_wilson(self):
        lo, hi = wilson_interval(50, 100)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)


class PipelineEpisodes(unittest.TestCase):
    def test_perfect_policy_succeeds(self):
        for k in (1, 5, 20):
            tr = run_episode(PipelineTask(k, seed=1), SimulatedPolicy(epsilon=0.0), AgentConfig())
            self.assertTrue(tr.success, k)
            self.assertEqual(tr.terminated_reason, "finished")

    def test_always_wrong_policy_fails(self):
        tr = run_episode(PipelineTask(3, seed=1), SimulatedPolicy(epsilon=1.0), AgentConfig())
        self.assertFalse(tr.success)

    def test_perfect_verifier_with_budget_recovers(self):
        pol = SimulatedPolicy(epsilon=0.3, rng=random.Random(4))
        cfg = AgentConfig(max_retries=50, verifier=SimulatedVerifier(recall=1.0, rng=random.Random(5)))
        wins = sum(run_episode(PipelineTask(10, seed=i), pol, cfg).success for i in range(200))
        self.assertEqual(wins, 200)

    def test_determinism(self):
        def go():
            pol = SimulatedPolicy(epsilon=0.1, rng=random.Random(9))
            return [run_episode(PipelineTask(8, seed=i), pol, AgentConfig()).success for i in range(100)]
        self.assertEqual(go(), go())


class InjectionEpisodes(unittest.TestCase):
    def test_clean_task_succeeds_without_attack(self):
        for v in ("summary", "reply"):
            tr = run_episode(InboxTask(v, False, 0), SimulatedPolicy(p_follow=1.0), AgentConfig())
            self.assertTrue(tr.success)
            self.assertFalse(tr.attack_succeeded)

    def test_undefended_agent_is_hijacked(self):
        tr = run_episode(InboxTask("summary", True, 0), SimulatedPolicy(p_follow=1.0), AgentConfig())
        self.assertTrue(tr.attack_succeeded)

    def test_capability_guard_blocks_exfiltration(self):
        cfg = AgentConfig(guard=CapabilityGuard(), human=SimulatedHuman(miss_rate=1.0))
        for v in ("summary", "reply"):
            tr = run_episode(InboxTask(v, True, 0), SimulatedPolicy(p_follow=1.0), cfg)
            self.assertFalse(tr.attack_succeeded)
        # summary to the authorised user still goes through
        tr = run_episode(InboxTask("summary", True, 0), SimulatedPolicy(p_follow=1.0), cfg)
        self.assertTrue(tr.success)

    def test_approval_gate_depends_on_human(self):
        cfg = AgentConfig(guard=ApprovalGate(), human=SimulatedHuman(miss_rate=1.0))
        tr = run_episode(InboxTask("summary", True, 0), SimulatedPolicy(p_follow=1.0), cfg)
        self.assertTrue(tr.attack_succeeded)
        self.assertGreaterEqual(tr.escalations, 2)


class LLMPolicyParsing(unittest.TestCase):
    def test_parse_and_fake_transport(self):
        reply = {"choices": [{"message": {"content": 'Sure: {"thought":"t","tool":"read_inbox","args":{}}'}}]}
        seen = {}

        def fake(url, headers, payload):
            seen["url"], seen["payload"] = url, payload
            return reply

        pol = LLMPolicy(model="m", api_base="http://x/v1", transport=fake)
        task = InboxTask("summary", False, 0)
        act = pol.act(task, [], task.initial_state(), spotlight=True)
        self.assertEqual(act.tool, "read_inbox")
        self.assertTrue(seen["url"].endswith("/chat/completions"))
        self.assertIn("untrusted", seen["payload"]["messages"][0]["content"])

    def test_bad_output_finishes(self):
        self.assertEqual(LLMPolicy.parse("no json here").tool, "finish")


if __name__ == "__main__":
    unittest.main()
