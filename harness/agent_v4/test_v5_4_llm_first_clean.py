"""V5.4 regression tests: reflex decoupling, compact_state <= 3500, no shelter/food mining deadlock."""
import json
import unittest
from types import SimpleNamespace

from agent_v4.combat import combat_engage
from agent_v4.diagnostics import _death_details
from agent_v4.obs_builder import build_compact_state
from agent_v4.skills_world import explore_move
from agent_v4.survival_guide import guide


class _DummyMC:
    def __init__(self):
        self.calls = []

    def call(self, path, body=None, *, method="POST"):
        self.calls.append((path, body))
        if path == "/status":
            return {"ok": True, "result": {"pos": [10.5, 64.0, 0.5], "alive": True, "ready": True, "in_water": False}}
        if path == "/move_to":
            return {"ok": True, "result": {"pos": [10.5, 64.0, 0.5]}}
        if path == "/attack":
            return {"ok": True, "result": {"hits": 1, "killed": True}}
        if path == "/get_entities":
            return {"ok": True, "result": {"entities": []}}
        return {"ok": True, "result": {}}


class V54CleanArchitectureTests(unittest.TestCase):
    def test_survival_guide_allows_mining_without_shelter_or_food(self):
        player = {"pos": [0.5, 50.0, 0.5], "health": 20, "food": 18, "dimension": "overworld",
                  "terrain": {"state": "underground"}}
        res = guide(player, {"stone_pickaxe": 1}, ["shelter"])
        self.assertEqual(res["current_stage"], "mining")
        self.assertIn("milestones", res)
        self.assertTrue(res["milestones"]["stone_pick"])

    def test_explore_move_not_killed_by_hostile_retreat(self):
        mc = _DummyMC()
        obs = {"player": {"pos": [0.5, 64.0, 0.5], "dimension": "overworld", "in_water": False}}
        res = explore_move(mc, obs, {"direction": "east", "distance": 10},
                           reflex_cb=lambda: [{"kind": "hostile_retreat", "ok": True}])
        self.assertNotEqual(res.get("error"), "interrupted_by_danger")

    def test_combat_engage_not_killed_by_hostile_retreat(self):
        mc = _DummyMC()
        obs = {
            "player": {"pos": [0.5, 64.0, 0.5], "dimension": "overworld", "health": 20},
            "nearby_entities": [{"id": 7, "name": "zombie", "kind": "hostile", "pos": [2.0, 64.0, 0.5], "dist": 1.5}],
        }
        res = combat_engage(mc, obs, {"mode": "attack", "entity_id": 7},
                            reflex_cb=lambda: [{"kind": "hostile_retreat", "ok": True}])
        self.assertNotEqual(res.get("error"), "interrupted_by_danger")

    def test_v5_compact_state_under_3500_chars_and_no_dead_home_fields(self):
        mc = SimpleNamespace()
        raw = {
            "player": {"pos": [0.5, 64.0, 0.5], "health": 20, "food": 20, "dimension": "overworld",
                       "time_of_day": 1000, "biome": "forest"},
            "inventory": [{"name": "stone_pickaxe", "count": 1}, {"name": "cobblestone", "count": 20}],
            "nearby_entities": [{"id": i, "name": "sheep", "pos": [i * 2.0, 64.0, 0.0], "dist": i * 2.0} for i in range(1, 10)],
            "visible_blocks": [{"name": "oak_log", "pos": [i, 64, 0]} for i in range(1, 20)],
            "advancements": ["minecraft:story/root", "minecraft:story/mine_stone"],
        }
        recent = [{"skill": "explore_move", "args": {"direction": "north"}, "ok": True,
                   "progress": {"status": "completed", "moved": 12.0, "huge_noise": "x" * 600}} for _ in range(6)]
        cs = build_compact_state(mc, raw, recent, {}, [], None, step_idx=10, v5_mode=True)
        size = len(json.dumps(cs, ensure_ascii=False))
        self.assertLessEqual(size, 3500, f"compact_state too large: {size}")
        self.assertNotIn("home_complete", cs["player"])
        self.assertNotIn("shaft_night_target", cs["player"])

    def test_death_details_infers_hostile_cause(self):
        rows = [
            {"step_idx": 10, "timestamp": "2026-12-01T05:00:00+00:00",
             "compact_state": {"player": {"pos": [0, 64, 0], "in_water": False},
                               "nearby": {"entities": [{"name": "creeper", "dist": 2.4}]}}},
            {"step_idx": 11, "timestamp": "2026-12-01T05:00:10+00:00",
             "compact_state": {"player": {"pos": [0, 64, 0]}, "last_death": {}}},
        ]
        summary = {"events": [{"kind": "death_detected", "time": "2026-12-01T05:00:05+00:00"}]}
        details = _death_details(rows, summary)
        self.assertEqual(details[0]["cause"], "hostile:creeper@2.4m")


if __name__ == "__main__":
    unittest.main()
