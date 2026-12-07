"""V4.6 official compatibility and night-survival contracts (offline only)."""
from __future__ import annotations

import re
from pathlib import Path
import unittest
from unittest.mock import patch

from agent_v4.obs_builder import build_compact_state, day_phase
from agent_v4.policy import POLICY_SYSTEM
from agent_v4.reflex import ReflexController
from agent_v4.runner import AgentV4Runner
from agent_v4.shelter import setup_shelter
from agent_v4.skills_world import explore_move
try:
    from shared.recipe_planner import RecipeCatalog
except ImportError:
    from harness.shared.recipe_planner import RecipeCatalog


class NoRecipeNetwork:
    def call(self, *args, **kwargs):
        raise AssertionError("static recipe loading must not use HTTP")


class ShaftWorld:
    """Three dry ground levels, with authoritative position after every dig."""
    def __init__(self):
        self.pos = [0, 65, 0]
        self.blocks = {}
        self.stock = {"dirt": 2}
        self.calls = []

    def block(self, point):
        return self.blocks.get(tuple(point), "dirt" if point[1] < 65 else "air")

    def call(self, path, body=None, *, method="POST"):
        self.calls.append((path, body))
        if path == "/get_block":
            return {"result": {"name": self.block(body["pos"])}}
        if path == "/inventory":
            return {"result": {"items": [{"name": k, "count": n}
                                           for k, n in self.stock.items() if n > 0]}}
        if path == "/status":
            return {"result": {"pos": self.pos[:], "ready": True, "alive": True}}
        if path == "/dig":
            point = body["pos"]
            self.blocks[tuple(point)] = "air"
            if point[0] == self.pos[0] and point[2] == self.pos[2] and point[1] < self.pos[1]:
                self.pos[1] = point[1]
            self.stock["dirt"] += 1
            return {"result": {"dug": "dirt"}}
        if path == "/place":
            p = [body["x"], body["y"], body["z"]]
            self.blocks[tuple(p)] = body["item"]
            self.stock[body["item"]] -= 1
            return {"result": {"placed": body["item"], "pos": p}}
        if path == "/move_to":
            self.pos = [body["x"], body.get("y", self.pos[1]), body["z"]]
            return {"result": {"pos": self.pos[:]}}
        raise AssertionError(path)


class OfficialCompatTests(unittest.TestCase):
    def test_all_crafting_dependencies_are_local(self):
        catalog = RecipeCatalog(NoRecipeNetwork(), {"inventory": [], "visible_blocks": []})
        catalog.load(["wooden_pickaxe", "stone_pickaxe", "crafting_table",
                      "furnace", "oak_door", "oak_log"])
        self.assertEqual(catalog.version, "1.21.11")
        self.assertEqual(catalog.get("oak_planks")["ingredients"], {"oak_log": 1})
        self.assertEqual(catalog.get("stone_pickaxe")["ingredients"]["cobblestone"], 3)
        self.assertEqual(catalog.entries["oak_log"]["status"], "no_crafting_recipe")
        self.assertIsNone(catalog.get("oak_log"))

    def test_official_endpoints_whitelisted_except_local_extensions(self):
        root = Path(__file__).resolve().parents[2]
        docs = (root / "api/docs/API.md").read_text(encoding="utf-8")
        documented = set(re.findall(
            r"(?m)^\s*(?:GET|POST|PUT|DELETE)\s+(/[a-z_0-9/-]+)", docs))
        self.assertIn("/status", documented)
        # This vendored API.md documents a local-only plugin that the
        # organizer's official server does not deploy.
        allow = documented - {"/recipe/lookup"}
        files = list((root / "harness/agent_v4").glob("*.py"))
        files.append(root / "harness/shared/recipe_planner.py")
        paths = {m for file in files for m in re.findall(
            r'\bcall\(\s*["\'](/[a-z_0-9/-]+)', file.read_text(encoding="utf-8"))}
        self.assertTrue(paths)
        self.assertEqual(paths - allow, set())
        self.assertNotIn("/recipe/lookup", paths)

    def test_day_phase_boundaries_and_compact_state(self):
        for tick, expected in [(0, "day"), (10499, "day"), (10500, "dusk"),
                               (12499, "dusk"), (12500, "night"), (22999, "night"),
                               (23000, "day"), (23999, "day"), (24000, "day")]:
            with self.subTest(tick=tick):
                self.assertEqual(day_phase(tick), expected)
        self.assertEqual(day_phase(None), "unknown")
        class MockMC:
            def call(self, *a, **kw):
                return {"result": {"advancements": []}}
        raw = {"player": {"pos": [0, 65, 0], "time_of_day": 11500}, "inventory": []}
        state = build_compact_state(MockMC(), raw, [], {}, [], None, 1)
        self.assertEqual(state["player"]["day_phase"], "dusk")
        self.assertFalse(state["player"]["is_day"])
        raw["player"].update(time_of_day=12628, is_day=True)
        night = build_compact_state(MockMC(), raw, [], {}, [], None, 2, v5_mode=True)
        self.assertEqual(night["player"]["day_phase"], "night")
        self.assertFalse(night["player"]["is_day"])
        raw["player"].update(time_of_day=23358, is_day=False)
        dawn = build_compact_state(MockMC(), raw, [], {}, [], None, 3, v5_mode=True)
        self.assertEqual(dawn["player"]["day_phase"], "day")
        self.assertTrue(dawn["player"]["is_day"])
        self.assertFalse(state["player"]["shelter_sealed"])
        self.assertLess(len(POLICY_SYSTEM), 700)

    def test_emergency_burrow_and_dawn_exit(self):
        mc = ShaftWorld()
        raw = {"player": {"pos": [0, 65, 0], "time_of_day": 11600},
               "inventory": [{"name": "dirt", "count": 2}]}
        result = setup_shelter(mc, raw, {})
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["progress"]["shelter_sealed"])
        self.assertEqual(result["progress"]["dug"], 3)
        self.assertEqual(mc.block([0, 64, 0]), "dirt")
        raw["player"] = {"pos": mc.pos[:], "time_of_day": 23000}
        emerged = explore_move(mc, raw, {"direction": "up"})
        self.assertTrue(emerged["ok"], emerged)
        self.assertGreaterEqual(mc.pos[1], 65)
        self.assertEqual(mc.block([0, 64, 0]), "air")

    def test_v5_explicit_night_ascent_uses_verified_refuge_exit(self):
        # Official step 25 dug two roof blocks via generic staircase, then
        # spent another 74 calls re-sealing; explicit V5 up owns that choice.
        mc = ShaftWorld()
        raw = {"player": {"pos": [0, 65, 0], "time_of_day": 11600},
               "inventory": [{"name": "dirt", "count": 2}]}
        built = setup_shelter(mc, raw, {})
        self.assertTrue(built["progress"]["shelter_sealed"],built)
        raw["_v5_mode"] = True
        raw["player"] = {"pos": mc.pos[:], "time_of_day": 18000,
                          "health": 20, "dimension": "overworld"}
        emerged = explore_move(mc, raw, {"direction": "up", "steps": 12})
        self.assertTrue(emerged["ok"], emerged)
        self.assertTrue(emerged["progress"]["roof_open"],emerged)
        self.assertGreaterEqual(mc.pos[1], 65)
        self.assertEqual(mc.block([0, 64, 0]), "air")

        unsafe = ShaftWorld()
        guarded = {"player": {"pos": [0, 65, 0], "time_of_day": 11600},
                   "inventory": [{"name": "dirt", "count": 2}]}
        self.assertTrue(setup_shelter(unsafe, guarded, {})["ok"])
        guarded["_v5_mode"] = True
        guarded["player"] = {"pos": unsafe.pos[:], "time_of_day": 18000,
                             "health": 5, "dimension": "overworld"}
        guarded["nearby"] = {"entities": [{"id": 9, "name": "skeleton",
                                             "type": "hostile", "dist": 3}]}
        blocked = explore_move(unsafe, guarded, {"direction": "up", "steps": 12})
        self.assertFalse(blocked["ok"],blocked)
        self.assertEqual(blocked["progress"]["detail"],"unsafe_emergence_hostiles")
        self.assertEqual(unsafe.block([0, 64, 0]),"dirt")

    def test_night_surface_navigation_preserves_model_chosen_distance(self):
        for hp, distance in ((1.33, 24), (20, 24), (20, 6)):
            with self.subTest(hp=hp, distance=distance):
                mc = ShaftWorld()
                raw = {"player": {"pos": [0, 65, 0], "health": hp,
                                  "time_of_day": 14500, "armor": []},
                       "inventory": []}
                result = explore_move(mc, raw, {"direction": "east", "distance": distance})
                self.assertTrue(result["ok"], result)
                self.assertIn("/move_to", [p for p, _ in mc.calls])

    def test_reflex_and_runner_defer_while_not_ready(self):
        mc = ShaftWorld()
        obs = {"player": {"ready": False, "alive": True, "pos": [0, 65, 0]},
               "nearby_entities": [{"name": "zombie", "type": "hostile",
                                    "dist": 1, "pos": [1, 65, 0]}]}
        _, events = ReflexController().tick(mc, obs)
        self.assertEqual(events[0]["kind"], "reflex_deferred_not_ready")
        self.assertEqual(mc.calls, [])
        runner = AgentV4Runner(mc, object(), None)
        states = iter([{"alive": True, "ready": True},
                       {"alive": True, "ready": False}])
        runner.status = lambda: next(states)
        runner.observe = lambda: {"player": {"pos": [0, 65, 0]}}
        waits = []
        runner.wait_ready = lambda: waits.append(True)
        self.assertIsNone(runner.step())
        self.assertEqual(waits, [True])
        self.assertFalse(any(p == "/move_to" for p, _ in mc.calls))

    def test_close_enemy_short_retreat_after_failed_long_path(self):
        mc = ShaftWorld()
        moves = []
        old_call = mc.call
        def flaky(path, body=None, *, method="POST"):
            if path == "/move_to":
                moves.append(body)
                if len(moves) == 1:
                    raise ValueError("path_not_found")
                return {"result": {"pos": [body["x"], 65, body["z"]]}}
            return old_call(path, body, method=method)
        mc.call = flaky
        obs = {"player": {"pos": [0, 65, 0], "time_of_day": 16000, "health": 10},
               "inventory": [], "nearby_entities": [
                   {"id": 3, "name": "zombie", "type": "hostile",
                    "pos": [2, 65, 0], "dist": 2}]}
        threat = {"level": "immediate", "immediate_hostiles": obs["nearby_entities"],
                  "watched_hostiles": [], "recent_hurt": False}
        with patch("agent_v4.reflex.assess_threats", return_value=threat):
            _, events = ReflexController(refresh=False).tick(mc, obs)
        self.assertTrue(any(e["kind"] == "hostile_retreat_short" and e["ok"] for e in events), events)
        self.assertEqual(len(moves), 2)
        self.assertIn(abs(moves[-1]["x"]), (6, 8))


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
