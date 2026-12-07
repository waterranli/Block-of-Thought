"""Offline regressions for safety polling, caches, and honest ascent feedback."""
from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from agent_v4.policy_v5 import _format_feedback
from agent_v4.runner import AgentV4Runner
from agent_v4.skills_world import _ascent_outcome, _navigation_outcome
from agent_v4.world_runtime import _Execution
from shared.core import Minecraft


class RuntimeAuditFixTests(unittest.TestCase):
    def test_read_burst_is_throttled_but_mutations_are_checked_twice(self):
        clock = [100.0]
        mc = Mock()
        mc.call.return_value = {"ok": True, "result": {}}
        safety = Mock(return_value=[])
        with patch("agent_v4.world_runtime.time.monotonic", side_effect=lambda: clock[0]):
            ex = _Execution(mc, "test", safety)
            for _ in range(8):
                ex.call("/get_block", {"pos": [1, 2, 3]})
            self.assertEqual(safety.call_count, 1)
            clock[0] += 1.4
            ex.call("/status", method="GET")
            self.assertEqual(safety.call_count, 1)
            clock[0] += 0.2
            ex.call("/inventory")
            self.assertEqual(safety.call_count, 2)
            ex.call("/move_to", {"x": 1, "y": 64, "z": 2})
            self.assertEqual(safety.call_count, 4)
            ex.call("/dig", {"pos": [1, 2, 3]})
            self.assertEqual(safety.call_count, 6)

    def test_food_use_preserves_terrain_cache_but_world_use_invalidates(self):
        mc = Minecraft()
        payload = {"ok": True, "result": {"name": "stone"}}
        mc._block_cache[(1, 64, 1)] = (100.0, payload)
        mc._block_cache[(30, 64, 30)] = (100.0, payload)
        response = Mock(ok=True, status_code=200)
        response.json.return_value = {"ok": True, "result": {"used": True}}
        with patch.object(mc.session, "request", return_value=response):
            mc.call("/use_item", {"item": "cooked_beef"})
            self.assertIn((1, 64, 1), mc._block_cache)
            self.assertIn((30, 64, 30), mc._block_cache)
            mc.call("/use_item", {"item": "bone_meal", "target": {"pos": [1, 64, 1]}})
            self.assertNotIn((1, 64, 1), mc._block_cache)
            self.assertIn((30, 64, 30), mc._block_cache)

    def test_partial_ascent_reports_remaining_and_budget(self):
        result = _ascent_outcome({"ok": True, "progress": {
            "steps_completed": 2, "climbed": 2, "error": "navigation_budget"}}, 12)
        self.assertTrue(result["ok"])
        self.assertEqual(result["progress"]["status"], "partial")
        self.assertEqual(result["progress"]["remaining_steps"], 10)
        feedback = _format_feedback({"skill": "explore_move", "args": {"direction": "up"}}, result)
        self.assertIn('"partial":true', feedback)
        self.assertIn('"remaining_steps":10', feedback)
        self.assertIn("上升尚未完成" if "上升尚未完成" in feedback else "尚有约10格未上升", feedback)
        done = _ascent_outcome({"ok": True, "progress": {"climbed": 2, "surface_reached": True}}, 12)
        self.assertEqual(done["progress"]["status"], "completed")
        self.assertEqual(done["progress"]["remaining_steps"], 0)
        moved = _navigation_outcome({"ok": True, "progress": {"reached": False, "moved": 2}})
        self.assertEqual(moved["progress"]["status"], "partial")
        reached = _navigation_outcome({"ok": True, "progress": {"reached": True}})
        self.assertEqual(reached["progress"]["status"], "completed")

    def test_reflex_events_do_not_leak_into_next_step(self):
        mc = Mock()
        mc.call.return_value = {"ok": True, "result": {"advancements": []}}
        policy = Mock()
        recorder = Mock()
        recorder.log_step.return_value = {"recorded": True}
        reflex = Mock()
        alert = {"kind": "hostile_retreat", "ok": True}
        raw = {"player": {"pos": [0.5, 64, 0.5]}}
        reflex.tick.side_effect = [(raw, [alert]), (raw, [])]
        runner = AgentV4Runner(mc, policy, recorder, reflex=reflex)
        decision = {"skill": "scan_surroundings", "args": {"block_types": ["stone"]}}
        result = {"skill": "scan_surroundings", "ok": True, "progress": {}}
        with patch.object(runner, "status", return_value={"alive": True, "ready": True}), \
             patch.object(runner, "observe", return_value=raw), \
             patch.object(runner, "compact", return_value={}), \
             patch("agent_v4.runner.choose_next_decision", return_value=decision), \
             patch("agent_v4.runner.record_skill_dispatch", return_value=result):
            self.assertIsNotNone(runner.step())
            self.assertEqual(recorder.log_step.call_args.kwargs["reflex_events"], [alert])
            self.assertEqual(runner.reflex_events, [])
            self.assertIsNotNone(runner.step())
            self.assertEqual(recorder.log_step.call_args.kwargs["reflex_events"], [])


if __name__ == "__main__":
    unittest.main()
