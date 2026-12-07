"""V4.3 integration regressions: no server, model request, or external state."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_v4.advancement_guide import recommend_next
from agent_v4.diagnostics import quality_stats, write_diagnostic_report
from agent_v4.obs_builder import _recent_steps
from agent_v4.policy import LocalPolicy, TeacherPolicy
from agent_v4.recovery import DeathAwareTeacherPolicy
from agent_v4.recorder import record_skill_dispatch, verified_sleep
from agent_v4.schema import validate_skill_call
from agent_v4.skills_resource import gather_block
from agent_v4.skills_world import explore_move
from agent_v4.shelter import setup_shelter
from agent_v4.test_b3_skills_resource import FakeMC, obs


class LocalRecorder:
    def log_event(self, *a, **kw):
        pass


class Teacher:
    def __init__(self):
        self.calls = 0

    def ask(self, *args, **kwargs):
        self.calls += 1
        return "{bad json", {}


class UnifiedTests(unittest.TestCase):
    def test_fallback_never_hides_under_success(self):
        decision = LocalPolicy(infer=lambda p, s: "not valid JSON").decide({})
        self.assertTrue(decision["fallback"])
        self.assertTrue(decision["fallback_reason"])
        result = record_skill_dispatch(
            LocalRecorder(), 0,
            lambda *a: {"ok": True, "skill": "scan_surroundings",
                        "progress": {"found": {}}, "error": None,
                        "api_calls": 1, "elapsed_s": .01},
            decision, {}, {})
        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback"])
        self.assertEqual(quality_stats([{"parsed_decision": decision,
                                         "skill_result": result}])["real_ok_rate"], 0.)
        recent = _recent_steps([{"skill": "scan_surroundings",
                                  "fallback": True,
                                  "fallback_reason": decision["fallback_reason"],
                                  "progress": {"found": {}}}])
        self.assertTrue(recent[0]["fallback"])
        self.assertEqual(recent[0]["fallback_reason"], decision["fallback_reason"])

    def test_repair_raw_text_preserved(self):
        fake = Teacher()
        policy = TeacherPolicy(teacher=fake)
        decision = policy.decide({"step": 0})
        self.assertEqual(fake.calls, 2)
        self.assertTrue(decision["fallback"])
        self.assertIn("FIRST: ", policy.last_raw_model_output)
        self.assertIn("{bad json", policy.last_raw_model_output)

    def test_recovery_policy_preserves_transport_diagnostic(self):
        class Failing:
            def ask(self, *args, **kw):
                raise RuntimeError("teacher_output_truncated:sample")

        policy = DeathAwareTeacherPolicy(teacher=Failing())
        decision = policy.decide({"step": 0})
        self.assertTrue(decision["fallback"])
        self.assertIn("teacher_output_truncated:sample", policy.last_raw_model_output)

    def test_scan_recent_coordinates_are_bounded(self):
        positions = [[n, 64, n] for n in range(100)]
        row = _recent_steps([{"skill": "scan_surroundings",
                              "progress": {"found": {"stone": positions},
                                           "total": 100, "radius": 32}}])[0]
        self.assertEqual(row["progress"]["found"]["stone"]["count"], 100)
        self.assertEqual(len(row["progress"]["found"]["stone"]["nearest"]), 2)
        self.assertLess(len(json.dumps(row)), 350)

    def test_explore_up_steps_alias_and_bounded_staircase(self):
        decision = {"reason": "上行", "skill": "explore_move",
                    "args": {"direction": "up", "steps": 6}}
        self.assertIsNone(validate_skill_call(decision))

        class BlockedMove:
            def call(self, path, payload=None, method="POST"):
                if path == "/move_to":
                    return {"ok": False, "error": {"code": "path_not_found"}}
                return {"ok": True, "result": {}}

        with patch("agent_v4.skills_world.ascend_staircase", return_value={
                "ok": True, "steps_completed": 3, "y_from": 35, "y_to": 38,
                "error": None}) as staircase:
            result = explore_move(BlockedMove(), {
                "player": {"pos": [0.5, 35., 0.5]},
                "inventory": {"stone_pickaxe": 1}}, decision["args"])
        self.assertTrue(result["ok"], result)
        self.assertEqual(staircase.call_args.kwargs["max_steps"], 6)
        self.assertEqual(staircase.call_args.args[2], 41)

    def test_gather_aliases_query_real_blocks(self):
        cases = {
            "raw_iron": ["iron_ore", "deepslate_iron_ore"],
            "coal": ["coal_ore", "deepslate_coal_ore"],
            "cobblestone": ["stone"],
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                mc = FakeMC({"stone_pickaxe": 1})
                gather_block(mc, obs(), {"block_types": [name], "count": 1})
                queries = [b["types"] for ep, b, _ in mc.calls if ep == "/find_blocks"]
                self.assertTrue(queries)
                self.assertEqual(queries[0], expected)

    def test_normal_stock_does_not_hard_block_gather(self):
        mc = FakeMC({"stone_pickaxe": 1, "cobblestone": 24},
                    [{"name": "stone", "pos": [1, 64, 0], "dist": 1}])
        result = gather_block(mc, obs(), {"block_types": ["stone"], "count": 1})
        self.assertTrue(result["ok"], result)

    def test_smelt_opportunity_rises_without_disabling_other_achievements(self):
        completed = {"minecraft:story/mine_stone", "minecraft:story/upgrade_tools"}
        inventory = {"raw_iron": 1, "coal": 1, "cobblestone": 8}
        recommended = recommend_next(completed, inventory, "overworld", 5)
        self.assertEqual(recommended[0]["id"], "minecraft:story/smelt_iron")
        self.assertGreater(len(recommended), 1)

    def test_verified_sleep_and_diagnostic_report(self):
        row = {"parsed_decision": {"skill": "interact_world",
                                   "args": {"action": "sleep"}},
               "skill_result": {"skill": "interact_world", "ok": True,
                                "progress": {"slept": True}}}
        self.assertTrue(verified_sleep(row))
        summary = {"run_id": "fixture", "duration_s": 1800, "steps": 1,
                   "death_count": 0, "advancements_final": [],
                   "final_inventory": {}, "score_est": 0, "stop_reason": "time_budget"}
        with tempfile.TemporaryDirectory() as folder:
            report = write_diagnostic_report(summary, [row], folder)
            self.assertTrue(Path(report).exists())
            self.assertEqual(summary["raw_ok_rate"], 1.0)
            self.assertEqual(summary["real_ok_rate"], 1.0)
            self.assertEqual(summary["behavior"]["verified_sleep"], 1)


if __name__ == "__main__":
    unittest.main()
