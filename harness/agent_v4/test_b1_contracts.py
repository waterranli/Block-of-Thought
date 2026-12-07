"""Contract tests, independent of a running game or a paid teacher model."""
import unittest

from harness.agent_v4 import advancement_guide as guide
from harness.agent_v4.schema import (
    SKILL_NAMES, detect_stuck_warning, parse_skill_call,
    validate_compact_state, validate_reflex_event, validate_skill_call,
    validate_skill_result,
)


class TestContracts(unittest.TestCase):
    def test_frozen_eight_skills(self):
        self.assertEqual(len(SKILL_NAMES), 8)
        self.assertIsNone(validate_skill_call({
            "reason": "烧铁", "skill": "smelt_item",
            "args": {"input_item": "raw_iron", "count": 3, "fuel_item": None},
        }))
        self.assertIn("未知 skill", validate_skill_call({"skill": "op", "args": {}}))

    def test_invalid_arguments_return_errors(self):
        samples = [
            {"reason": "bad", "skill": [], "args": {}},
            {"skill": "gather_block", "args": {"block_types": ["oak_log"], "count": 2}},
            {"skill": "gather_block", "args": {"block_types": [], "count": 2}},
            {"skill": "craft_chain", "args": {"item": "stone_pickaxe", "count": -1}},
            {"skill": "mine_down", "args": {"target_y": None}},
            {"skill": "explore_move", "args": {"direction": "up"}},
            {"reason": "move", "skill": "explore_move", "args": {"direction": []}},
            {"reason": "fight", "skill": "combat_engage", "args": {"mode": []}},
            {"skill": "interact_world", "args": {"action": "teleport"}},
            {"skill": "scan_surroundings", "args": {"block_types": ["iron_ore"], "radius": 1000}},
        ]
        self.assertTrue(all(isinstance(validate_skill_call(s), str) for s in samples))
        value, error = parse_skill_call("not json")
        self.assertIsNone(value)
        self.assertIn("JSON", error)

    def test_skill_result_and_reflex_validation(self):
        self.assertIsNone(validate_skill_result({
            "ok": False, "skill": "gather_block", "progress": {"gained": {}},
            "error": "not_found", "api_calls": 4, "elapsed_s": 0.2
        }))
        self.assertIn("api_calls", validate_skill_result({
            "ok": False, "skill": "gather_block", "progress": {},
            "error": "none", "api_calls": -1, "elapsed_s": 0.1
        }))
        self.assertIsNone(validate_reflex_event({"kind": "oxygen_rescue", "ok": True}))
        self.assertIsNotNone(validate_reflex_event({"error": "unknown"}))

    def test_stuck_three_failures_or_no_progress(self):
        failed = [{"skill": "gather_block", "ok": False, "progress": {}}] * 3
        self.assertIsNotNone(detect_stuck_warning(failed))
        self.assertIsNone(detect_stuck_warning(failed[:2]))
        self.assertIsNotNone(detect_stuck_warning([
            {"skill": "gather_block", "ok": True, "progress": {"gained": {"oak_log": 0}}},
        ] * 3))
        self.assertIsNone(detect_stuck_warning([
            {"skill": "gather_block", "ok": True, "progress": {"gained": {"oak_log": 1}}},
        ] * 3))


class TestAdvancementGuide(unittest.TestCase):
    def test_scoring_from_actual_rules(self):
        table = guide.scored_advancements()
        self.assertGreaterEqual(len(table), 80)
        self.assertEqual(table["minecraft:story/iron_tools"]["points"], 5)
        self.assertEqual(table["minecraft:story/enter_the_nether"]["points"], 30)
        self.assertNotIn("minecraft:nether/fast_travel", table)
        self.assertTrue(table["minecraft:nether/all_effects"]["conditional"])
        self.assertEqual(guide.score_completed({"minecraft:story/iron_tools",
                                                "minecraft:story/enter_the_nether"}), 35)

    def test_parse_real_api_envelope(self):
        ids = guide.parse_completed({"ok": True, "result": {"advancements": [
            {"id": "minecraft:story/mine_stone", "status": "completed"},
            {"id": "minecraft:story/iron_tools", "status": "in_progress"},
        ]}})
        self.assertEqual(ids, {"minecraft:story/mine_stone"})

    def test_inventory_changes_recommendation(self):
        completed = {"minecraft:story/mine_stone", "minecraft:story/upgrade_tools"}
        before = guide.recommend_next(completed, {"cobblestone": 4}, "overworld", 5)
        after = guide.recommend_next(completed, {"raw_iron": 4, "furnace": 1, "coal": 3}, "overworld", 5)
        self.assertTrue(any("smelt_iron" in row["id"] for row in after))
        self.assertLess(
            [row["id"] for row in after].index("minecraft:story/smelt_iron"),
            [row["id"] for row in before].index("minecraft:story/smelt_iron")
            if "minecraft:story/smelt_iron" in [row["id"] for row in before] else 99,
        )
        self.assertTrue(all(row["points"] > 0 and "hint" in row for row in after))
        self.assertFalse(any("all_effects" in row["id"] for row in after))


if __name__ == "__main__":
    unittest.main()
