"""V5.2 partial progress and persistent teacher memory regressions."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_v4.obs_builder import _recent_steps
from agent_v4.policy_v5 import V5TeacherPolicy, _format_feedback
from agent_v4.skills_resource import gather_block
from agent_v4.test_b3_skills_resource import FakeMC
from agent_v4.world_memory import compact_summary, note_step


def wood_world():
    mc = FakeMC({"stone_axe": 1}, blocks=[
        {"name": "oak_log", "pos": [10, 64, 0], "dist": 10.0}])
    raw = {"player": {"pos": [0.5, 64.0, 0.5],
                      "dimension": "overworld"},
           "inventory": {"stone_axe": 1}}
    return mc, raw


class PartialGatherTests(unittest.TestCase):
    def test_real_approach_partial_remains_optional_for_model(self):
        mc, raw = wood_world()
        with patch("agent_v4.skills_resource._navigate", return_value={
            "ok": True, "progress": {
                "to": [2.0, 64.0, 0.5], "navigation_status": "progress"}}):
            result = gather_block(mc, raw, {
                "block_types": ["oak_log"], "count": 2, "radius": 24})
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["progress"]["partial"])
        self.assertEqual(result["progress"]["target_pos"], [10, 64, 0])
        self.assertGreater(result["progress"]["distance_reduced"], 1)
        self.assertGreater(result["progress"]["remaining_distance"], 4.5)
        self.assertFalse(any(path == "/dig" for path, _, _ in mc.calls))
        decision = {"skill": "gather_block", "args": {"block_types": ["oak_log"]}}
        note_step(mc, "overworld", decision, result)
        task = compact_summary(mc, "overworld", [2, 64, .5])["working_task"]
        self.assertEqual(task["target_pos"], [10, 64, 0])
        self.assertEqual(decision["args"], {"block_types": ["oak_log"]})

    def test_no_progress_does_not_falsely_complete_gather(self):
        mc, raw = wood_world()
        with patch("agent_v4.skills_resource._navigate", return_value={
            "ok": False, "error": "blocked_or_unreachable", "progress": {
                "to": [0.5, 64, .5], "navigation_status": "blocked"}}):
            result = gather_block(mc, raw, {
                "block_types": ["oak_log"], "count": 1, "radius": 24})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "action_unverified")
        self.assertEqual(result["progress"]["detail"], "resource_approach_incomplete")
        self.assertEqual(result["progress"]["distance_reduced"], 0.0)
        self.assertFalse(result["progress"].get("partial", False))

    def test_hazard_after_motion_remains_failure(self):
        mc, raw = wood_world()
        with patch("agent_v4.skills_resource._navigate", return_value={
            "ok": False, "error": "hazard_detected", "progress": {
                "to": [2.5, 64, .5], "navigation_status": "blocked"}}):
            result = gather_block(mc, raw, {
                "block_types": ["oak_log"], "count": 1, "radius": 24})
        self.assertFalse(result["ok"])
        self.assertFalse(result["progress"].get("partial", False))


class PolicyMemoryTests(unittest.TestCase):
    def test_local_qwen_minimal_json_reuses_existing_plan_and_memory(self):
        from agent_v4.local_qwen import QWEN_FORMAT_HINT
        policy = V5TeacherPolicy(teacher=object(), provider="local-qwen")
        policy.plan = ["返回洞口"]
        policy.memory = ["矿道坐标已验证"]
        decision, error = policy._normalize_v5_output({
            "reason": "避开怪物", "skill": "explore_move",
            "args": {"direction": "west", "distance": 4}})
        self.assertIsNone(error)
        self.assertEqual(decision["plan"], ["返回洞口"])
        self.assertEqual(decision["memory"], ["矿道坐标已验证"])
        self.assertIn("不输出thought", QWEN_FORMAT_HINT)
        self.assertLess(len(QWEN_FORMAT_HINT), 440)

    def test_teacher_memory_is_versioned_and_world_isolated(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.json"
            policy = V5TeacherPolicy(teacher=object(), memory_file=path,
                                     world_id="world-A")
            decision, error = policy._normalize_v5_output({
                "thought": "记录地标", "plan": ["回矿道"], "memory": [
                    "矿洞在东边", "山谷有树"],
                "skill": "scan_surroundings",
                "args": {"block_types": ["oak_log"]}})
            self.assertIsNone(error)
            self.assertTrue(path.exists())
            saved = json.loads(path.read_text())
            self.assertEqual(saved["schema_version"], 1)
            restored = V5TeacherPolicy(teacher=object(), memory_file=path,
                                       world_id="world-A")
            self.assertEqual(restored.memory, decision["memory"])
            restored.on_death()
            self.assertEqual(restored.plan, [])
            self.assertEqual(restored.memory, ["矿洞在东边", "山谷有树"])
            separate = V5TeacherPolicy(teacher=object(), memory_file=path,
                                       world_id="world-B")
            self.assertEqual(separate.memory, [])

    def test_latest_feedback_preserves_causal_details_without_raw_api_dump(self):
        result = {"ok": True, "progress": {
            "status": "partial", "partial": True,
            "approach": {"to": [4, 70, 8]}, "remaining_distance": 5.3,
            "distance_reduced": 1.1, "target_pos": [10, 70, 8],
            "breach_pos": [3, 69, 8], "stair_error": "blocked_by_self",
            "fallback_skipped_reason": "stance_changed",
            "return_anchor": [2, 71, 8], "support_restored": False,
            "api_response": "unrelated large blob"}}
        decision = {"skill": "gather_block"}
        text = _format_feedback(decision, result)
        for key in ("approach", "remaining_distance", "distance_reduced",
                    "breach_pos", "stair_error", "fallback_skipped_reason",
                    "return_anchor", "support_restored"):
            self.assertIn(key, text)
        self.assertNotIn("api_response", text)
        rows = _recent_steps([{"skill": "gather_block",
                               "progress": result["progress"]}],
                             full_progress=True)
        self.assertEqual(rows[0]["progress"]["breach_pos"], [3, 69, 8])
        self.assertNotIn("api_response", rows[0]["progress"])

    def test_causal_rejections_and_recovery_hint_survive_v5_compaction(self):
        progress = {
            "detail": "not_found_or_blocked",
            "collection": {"observed": 30, "last_error": "preparation_ray_blocked",
                           "rejected": {"missing_tool": 4, "needs_approach": 2,
                                        "candidate_budget": 1, "unknown": 1}},
            "access_rejections": {"protected_support": 3, "candidate_budget": 2},
            "next_step_hint": "Change to a dry, reachable stance before retrying",
            "requested_count": 4, "remaining_count": 3, "goal_met": False,
            "protection_reason": "home_region", "pickup_failures": 1}
        decision = {"skill": "gather_block"}
        feedback = _format_feedback(decision, {"ok": False, "progress": progress})
        for key in ("missing_tool", "preparation_ray_blocked", "protected_support",
                    "remaining_count", "home_region", "next_step_hint"):
            self.assertIn(key, feedback)
        rows = _recent_steps([{"skill": "gather_block", "progress": progress}],
                             full_progress=True)
        brief = rows[0]["progress"]
        self.assertEqual(brief["collection"]["last_error"], "preparation_ray_blocked")
        self.assertEqual(brief["access_rejections"]["protected_support"], 3)
        self.assertEqual(brief["remaining_count"], 3)
        self.assertEqual(brief["goal_met"], False)
        self.assertNotIn("observed", brief["collection"])

    def test_partial_ok_without_verified_change_does_not_reset_failure_count(self):
        policy = V5TeacherPolicy(teacher=object(), enable_thinking=True)
        policy.on_step_result({"skill": "explore_move"},
                              {"ok": False, "progress": {}})
        policy.on_step_result({"skill": "explore_move"},
                              {"ok": True, "progress": {"status": "partial",
                                                       "partial": True, "moved": 0}})
        self.assertEqual(policy._consecutive_failures, 2)
        self.assertTrue(policy._should_think({"step": 3}))
        policy.on_step_result({"skill": "explore_move"},
                              {"ok": True, "progress": {"status": "partial",
                                                       "partial": True, "moved": 1.4}})
        self.assertEqual(policy._consecutive_failures, 0)


if __name__ == "__main__":
    unittest.main()
