"""Model infrastructure failures cannot become invented Minecraft actions."""
from collections import Counter
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from agent_v4.policy_v5 import V5TeacherPolicy, TeacherTransportUnavailable
from agent_v4.recorder import record_policy_decision
from agent_v4.run_loop import run_agent_loop
from agent_v4.runner import AgentV4Runner


def state():
    return {"step": 0, "player": {"pos": [0.5, 64, 0.5]},
            "inventory": {}, "nearby": {"blocks": {}, "entities": []}}


class ModelTransportTests(unittest.TestCase):
    def test_short_transport_outage_recovers_without_fabricating_scan(self):
        class Teacher:
            calls = 0
            def ask(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise ConnectionError("gateway temporarily unreachable")
                return ({"thought": "继续原来的采矿意图",
                         "skill": "mine_down", "args": {"target_y": 45}},
                        {"total_tokens": 42})

        policy = V5TeacherPolicy(teacher=Teacher())
        with self.assertRaises(TeacherTransportUnavailable):
            policy.decide(state())
        self.assertEqual(policy.last_error, "teacher_transport_error")
        self.assertIsNone(policy._pending_turn)
        choice = policy.decide(state())
        self.assertEqual(choice["skill"], "mine_down")
        self.assertNotIn("fallback", choice)
        self.assertEqual(policy._transport_failures, 0)

    def test_persistent_failure_stops_after_two_requests_without_game_actions(self):
        class Agent:
            def __init__(self):
                self.mc = SimpleNamespace()
                self.step_count = 0
                self.errors = Counter()
                self.poll_s = .1
                self.events = []
                self.calls = 0
                self._water_watch_stop = threading.Event()
                self._water_watch_thread = None
            def wait_ready(self):
                pass
            def step(self):
                self.calls += 1
                raise TeacherTransportUnavailable("HTTP 502")
            def event(self, kind, **fields):
                self.events.append({"kind": kind, **fields})

        agent = Agent()
        with patch("agent_v4.run_loop.time.sleep"):
            outcome = run_agent_loop(
                agent, max_seconds=30, max_actions=20,
                summarize=lambda a, begin, max_actions, stop_reason: {
                    "stop_reason": stop_reason})
        self.assertEqual(outcome["stop_reason"], "model_unavailable")
        self.assertEqual(agent.calls, 2)
        self.assertEqual(agent.step_count, 0)
        self.assertEqual(len([e for e in agent.events if
                              e["kind"] == "model_unavailable"]), 2)

    def test_runner_does_not_swallow_unavailable_transport(self):
        mc, policy, recorder = Mock(), Mock(), Mock()
        runner = AgentV4Runner(mc, policy, recorder)
        with (patch.object(runner, "status", return_value={
                  "ready": True, "alive": True}),
              patch.object(runner, "observe", return_value={
                  "player": {"pos": [0.5, 64, 0.5]}}),
              patch.object(runner, "compact", return_value={}),
              patch.object(runner, "advancement_ids", return_value=set()),
              patch.object(runner, "reflex") as reflex,
              patch("agent_v4.runner.choose_next_decision",
                    side_effect=TeacherTransportUnavailable("gateway down"))):
            reflex.tick.return_value = ({"player": {"pos": [0.5, 64, 0.5]}}, [])
            with self.assertRaises(TeacherTransportUnavailable):
                runner.step()
        self.assertEqual(runner.step_count, 0)

    def test_request_event_reports_failure_without_model_decision(self):
        class Recorder:
            def __init__(self):
                self.events = []
            def log_event(self, kind, **fields):
                self.events.append((kind, fields))

        class Policy:
            last_error = "teacher_transport_error"
            def decide(self, state):
                raise TeacherTransportUnavailable("temporary outage")

        recorder = Recorder()
        with self.assertRaises(TeacherTransportUnavailable):
            record_policy_decision(recorder, 18, Policy(), state())
        kinds = [kind for kind, _ in recorder.events]
        self.assertEqual(kinds, ["model_request_started", "model_request_finished"])
        self.assertEqual(recorder.events[-1][1]["error"], "teacher_transport_error")


if __name__ == "__main__":
    unittest.main()
