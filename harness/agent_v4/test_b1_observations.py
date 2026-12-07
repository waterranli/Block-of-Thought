"""Mock real Minecraft.observe and /advancements wire shapes."""
import json
import unittest

from harness.agent_v4.obs_builder import build_compact_state, MAX_COMPACT_CHARS
from harness.agent_v4.schema import validate_compact_state


class FakeMinecraft:
    def __init__(self):
        self.calls = []

    def call(self, path, args):
        self.calls.append((path, args))
        return {"ok": True, "result": {"advancements": [
            {"id": "minecraft:story/mine_stone", "status": "completed"},
            {"id": "minecraft:story/iron_tools", "status": "in_progress"},
        ]}}


def raw_example():
    return {
        "player": {"pos": [10.5, 64, -5.2], "dimension": "overworld", "health": 18,
                   "food": 19, "oxygen": 20, "time_of_day": 3000, "is_day": True,
                   "biome": "forest", "held": {"name": "wooden_pickaxe"},
                   "on_fire": False, "submerged": False},
        "inventory": [
            {"name": "oak_log", "count": 3, "slot": 0},
            {"name": "oak_log", "count": 2, "slot": 1},
            {"name": "cobblestone", "count": 8, "slot": 2},
        ],
        "equipment": {"armor": {"chest": {"name": "leather_chestplate"}}},
        "visible_blocks": [
            {"name": "oak_log", "pos": [11, 64, -4], "dist": 1.1},
            {"name": "oak_log", "pos": [12, 64, -4], "dist": 2.2},
        ],
        "nearby_entities": [
            {"id": 1, "type": "animal", "name": "cow", "dist": 4},
            {"id": 2, "type": "hostile", "name": "zombie", "dist": 6},
            {"id": 3, "type": "item", "name": "item", "item": "oak_logx2", "dist": 1},
        ],
    }


class TestObservationBuilder(unittest.TestCase):
    def test_foreign_oxygen_never_reaches_compact_policy_state(self):
        raw = raw_example()
        raw["player"].update({"oxygen": 400, "oxygen_valid": False})
        state = build_compact_state(FakeMinecraft(), raw, [], {}, [], None, 0)
        self.assertIsNone(state["player"]["oxygen"])
        self.assertFalse(state["player"]["oxygen_valid"])

    def test_dry_near_surface_stone_precedes_riverbed_stone(self):
        raw = raw_example()
        raw["visible_blocks"] = [
            {"name": "stone", "pos": [11, 59, -5]},
            {"name": "stone", "pos": [11, 63, -5]},
            {"name": "stone", "pos": [12, 60, -5]},
            {"name": "stone", "pos": [12, 64, -5]}]
        state = build_compact_state(FakeMinecraft(), raw, [], {}, [], None, 0)
        shown = state["nearby"]["blocks"]["stone"]
        self.assertEqual([p[1] for p in shown[:2]], [63.0, 64.0])
        self.assertEqual(len(shown), 3)

    def test_compact_contract_and_refresh_cadence(self):
        mc = FakeMinecraft()
        raw = raw_example()
        one = build_compact_state(mc, raw, [], {}, [], None, 0)
        self.assertIsNone(validate_compact_state(one))
        self.assertEqual(one["inventory"]["oak_log"], 5)
        self.assertEqual(one["player"]["held"], "wooden_pickaxe")
        self.assertEqual(one["player"]["armor"], ["leather_chestplate"])
        self.assertEqual(one["nearby"]["entities"][0]["name"], "zombie")
        self.assertEqual(one["advancements"]["completed_count"], 1)
        self.assertEqual(one["advancements"]["score_est"], 5)
        self.assertEqual(len(mc.calls), 1)
        self.assertEqual(mc.calls[0][0], "/advancements")
        build_compact_state(mc, raw, [], {}, [], None, 1)
        build_compact_state(mc, raw, [], {}, [], None, 2)
        self.assertEqual(len(mc.calls), 1)
        build_compact_state(mc, raw, [], {}, [], None, 3)
        self.assertEqual(len(mc.calls), 2)
        raw["inventory"][0]["count"] = 6
        build_compact_state(mc, raw, [], {}, [], None, 4)
        self.assertEqual(len(mc.calls), 3)

    def test_compression_limits_and_memory_merge(self):
        mc = FakeMinecraft()
        raw = raw_example()
        raw["visible_blocks"] += [
            {"name": "block_" + str(i % 60), "pos": [i, 64, i // 2]}
            for i in range(500)
        ]
        raw["nearby_entities"] += [
            {"id": i + 10, "type": "animal", "name": "animal_" + str(i), "dist": i}
            for i in range(60)
        ]
        raw["inventory"] += [{"name": "item_" + str(i), "count": 1, "slot": i}
                             for i in range(70)]
        mem = {"found": {"diamond_ore": [[20, 20, 20], [21, 20, 20], [22, 20, 20], [23, 20, 20]]}}
        state = build_compact_state(mc, raw, [], mem, [], None, 0)
        self.assertLessEqual(len(json.dumps(state, ensure_ascii=False, separators=(",", ":"))),
                             MAX_COMPACT_CHARS)
        self.assertLessEqual(len(state["nearby"]["blocks"]), 20)
        self.assertLessEqual(len(state["nearby"]["blocks"]["diamond_ore"]), 3)
        self.assertLessEqual(len(state["nearby"]["entities"]), 8)
        self.assertLessEqual(len(state["nearby"]["drops"]), 5)
        self.assertIsNone(validate_compact_state(state))

    def test_three_failures_stuck_warning(self):
        steps = [{"skill": "gather_block", "ok": False, "error": "not_found"}] * 3
        state = build_compact_state(FakeMinecraft(), raw_example(), steps, {}, [], None, 0)
        self.assertIn("连续3次", state["stuck_warning"])

    def test_large_failed_scan_history_never_exceeds_budget(self):
        steps = [{"skill": "scan_surroundings", "ok": False, "progress": {
            "found": {"ore": ["unusually_long_observation" * 500]}
        }}] * 3
        state = build_compact_state(FakeMinecraft(), raw_example(), steps, {}, [
            {"kind": "danger", "detail": "x" * 10000}
        ], None, 0)
        self.assertLessEqual(len(json.dumps(state, ensure_ascii=False, separators=(",", ":"))),
                             MAX_COMPACT_CHARS)

    def test_advancement_api_failure_is_nonfatal(self):
        class Broken(FakeMinecraft):
            def call(self, path, args):
                raise RuntimeError("API unavailable")
        state = build_compact_state(Broken(), raw_example(), [], {}, [], None, 0)
        self.assertEqual(state["advancements"]["score_est"], 0)


if __name__ == "__main__":
    unittest.main()
