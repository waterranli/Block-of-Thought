"""Offline, deterministic tests for bounded targeted underground excavation."""
import math
import time
import unittest

from agent_v4.mining import excavate_nearby_ore
from agent_v4.reachability import cache_for
from agent_v4.skills_resource import _Client, gather_block, mine_down


class OreWorld:
    def __init__(self, ore=(3, 35, 0), pos=(.5, 35, .5), blocks=None):
        self.ore, self.pos = ore, list(pos)
        self.blocks = dict(blocks or {})
        self.blocks[ore] = "iron_ore"
        self.raw = 0
        self.defer_drop = False
        self.pending_drop = False
        self.calls = []

    def call(self, endpoint, body=None, method="POST"):
        self.calls.append((endpoint, body))
        if endpoint == "/find_blocks":
            found = self.blocks.get(self.ore) == "iron_ore" and math.dist(
                self.pos, self.ore) <= body["radius"]
            return {"ok": True, "result": {"blocks": [
                {"name": "iron_ore", "pos": list(self.ore)}] if found else []}}
        if endpoint == "/get_block":
            return {"ok": True, "result": {"name": self.blocks.get(
                tuple(body["pos"]), "air")}}
        if endpoint == "/status":
            return {"ok": True,"result":{"pos":self.pos[:],"in_water":False,"submerged":False}}
        if endpoint == "/inventory":
            return {"ok": True, "result": {"items": [
                {"name": "stone_pickaxe", "count": 1},
                {"name": "raw_iron", "count": self.raw}]}}
        if endpoint == "/dig":
            place = tuple(body["pos"])
            if place == self.ore and self.blocks.get((1, 36, 0)) == "stone":
                raise RuntimeError("blocked_by_wall")
            if place == self.ore and math.dist(self.pos, self.ore) > 4:
                raise RuntimeError("too_far")
            if self.blocks.get(place, "air") == "air":
                raise RuntimeError("dig_air")
            self.blocks.pop(place)
            if place == self.ore:
                if self.defer_drop:
                    self.pending_drop = True
                else:
                    self.raw += 1
        if endpoint == "/move_to":
            x, y, z = body["x"], body["y"], body["z"]
            if any(self.blocks.get((x, y + d, z), "air") != "air" for d in (0, 1)):
                raise RuntimeError("path_not_found")
            self.pos = [x + .5, y, z + .5]
            if self.pending_drop and math.dist(self.pos, self.ore) <= 2:
                self.raw += 1
                self.pending_drop = False
            return {"ok": True, "result": {"pos": list(self.pos)}}
        return {"ok": True, "result": {}}


def excavation(mc, steps=6):
    return excavate_nearby_ore(_Client(mc), list(mc.pos),
                               ("iron_ore", "deepslate_iron_ore"),
                               {"stone_pickaxe": 1}, cache_for(mc, mc.pos),
                               lambda: False, max_steps=steps)


class TargetedExcavationTests(unittest.TestCase):
    def test_budgeted_excavation_preserves_ore_until_drop_is_reachable(self):
        mc = OreWorld(ore=(0, 33, 0), blocks={(0, 32, 0): "stone"})
        result = excavate_nearby_ore(
            _Client(mc), list(mc.pos), ("iron_ore",),
            {"stone_pickaxe": 1}, cache_for(mc, mc.pos), lambda: False,
            deadline=time.monotonic() + 10)
        self.assertFalse(result["ok"])
        self.assertEqual(mc.blocks[mc.ore], "iron_ore")
        self.assertNotIn(mc.ore, [tuple(b["pos"]) for ep, b in mc.calls if ep == "/dig"])

    def test_budgeted_excavation_digs_ore_when_pickup_is_near(self):
        mc = OreWorld(ore=(1, 35, 0), blocks={(1, 34, 0): "stone"})
        result = excavate_nearby_ore(
            _Client(mc), list(mc.pos), ("iron_ore",),
            {"stone_pickaxe": 1}, cache_for(mc, mc.pos), lambda: False,
            deadline=time.monotonic() + 10)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["gained"].get("raw_iron"), 1)

    def test_nearby_ore_breaks_one_wall_then_collects(self):
        mc = OreWorld(blocks={(1, 36, 0): "stone"})
        result = excavation(mc)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["gained"].get("raw_iron"), 1)
        digs = [tuple(b["pos"]) for ep, b in mc.calls if ep == "/dig"]
        self.assertIn((1, 36, 0), digs)
        self.assertEqual(digs[-1], mc.ore)
        self.assertLessEqual(result["dug_blocks"], 8)

    def test_six_step_downstairs_and_horizontal_ore_collection(self):
        supports = {(x, 31 if x >= 3 else 34 - x, 0): "stone"
                    for x in range(1, 6)}
        walls = {(1, y, 0): "stone" for y in (34, 35, 36)}
        walls.update({(2, y, 0): "stone" for y in (33, 34, 35)})
        walls.update({(3, y, 0): "stone" for y in (32, 33)})
        mc = OreWorld(ore=(7, 32, 0), blocks={**supports, **walls})
        first = excavation(mc)
        self.assertTrue(first["ok"], first)  # Verified partial tunnel progress.
        result = excavation(mc)
        self.assertTrue(result["ok"], result)
        self.assertEqual(mc.raw, 1)
        self.assertLessEqual(first["dug_blocks"], 8)
        self.assertLessEqual(result["dug_blocks"], 8)
        self.assertLessEqual(first["steps_completed"] + result["steps_completed"], 6)
        moves = [b for ep, b in mc.calls if ep == "/move_to"]
        self.assertTrue(any(b["y"] < 35 for b in moves))
        self.assertEqual(len(moves), len({(b["x"], b["y"], b["z"]) for b in moves}))

    def test_mined_ore_requires_approach_to_collect_drop(self):
        mc = OreWorld(blocks={(1, 34, 0): "stone"})
        mc.defer_drop = True
        result = excavation(mc)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["gained"]["raw_iron"], 1)
        self.assertGreaterEqual(result["steps_completed"], 1)

    def test_water_and_lava_stop_and_mark_ore(self):
        for hazard in ("water", "lava"):
            with self.subTest(hazard=hazard):
                mc = OreWorld(ore=(8, 35, 0), blocks={
                    (1, 34, 0): "stone", (1, 35, 0): hazard})
                result = excavation(mc)
                self.assertFalse(result["ok"], result)
                self.assertTrue(cache_for(mc).block_blocked("iron_ore", mc.ore))
                self.assertNotIn("/move_to", [ep for ep, _ in mc.calls])

    def test_no_new_block_progress_caches_target_without_backtracking(self):
        mc = OreWorld(ore=(12, 35, 0), blocks={
            (x, 34, 0): "stone" for x in range(1, 8)})
        result = excavation(mc)
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["error"], "ore_no_new_blocks")
        moves = [b for ep, b in mc.calls if ep == "/move_to"]
        self.assertEqual(len(moves), len({b["x"] for b in moves}))
        self.assertEqual([b["x"] for b in moves], sorted(b["x"] for b in moves))
        self.assertIsNone(excavation(mc))

    def test_both_existing_skill_entrypoints_reuse_module(self):
        mc = OreWorld(blocks={(1, 36, 0): "stone"})
        observation = {"player": {"pos": list(mc.pos), "terrain":{"state":"underground"}}}
        result = mine_down(mc, observation, {"target_y": 32, "steps": 6})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"].get("mode"), "targeted_ore")
        mc = OreWorld(blocks={(1, 36, 0): "stone", (1, 34, 0): "stone",
                              (2, 34, 0): "stone", (3, 34, 0): "stone"})
        result = gather_block(mc, observation, {"block_types": ["iron_ore"],
                                                "count": 1, "radius": 12})
        self.assertTrue(result["ok"], result)
        self.assertEqual(mc.raw, 1)

    def test_buried_ore_reaches_directed_entry_before_cooldown(self):
        ore = (2, 32, 0)
        covered = {(2, 31, 0): "stone", (2, 33, 0): "stone", (1, 32, 0): "stone",
                   (3, 32, 0): "stone", (2, 32, -1): "stone",
                   (2, 32, 1): "stone"}
        mc = OreWorld(ore=ore, pos=(.5, 36, .5), blocks=covered)
        result = gather_block(mc, {"player": {"pos": list(mc.pos), "terrain":{"state":"underground"}}},
                              {"block_types": ["iron_ore"], "count": 1})
        self.assertIn("excavation", result["progress"], result)

    def test_iron_pick_can_extract_both_diamond_variants(self):
        from agent_v4.mining import _pick
        for ore in ("diamond_ore", "deepslate_diamond_ore"):
            with self.subTest(ore=ore):
                self.assertEqual(_pick({"iron_pickaxe": 1}, ore), "iron_pickaxe")
                self.assertIsNone(_pick({"stone_pickaxe": 1}, ore))
        self.assertIsNone(_pick({"wooden_pickaxe": 1}, "iron_ore"))
        self.assertIsNone(_pick({"wooden_pickaxe": 1}, "copper_ore"))

    def test_remote_ore_uses_directed_approach_before_flat_navigation(self):
        from unittest.mock import patch
        mc = OreWorld(ore=(6, 32, 0), pos=(.5, 35, .5))
        obs = {"player": {"pos": list(mc.pos), "terrain": {"state":"underground"}}}
        directed = {"ok": True, "target": list(mc.ore), "ore": "iron_ore",
                    "dug_blocks": 2, "steps_completed": 1, "gained": {}, "error": None}
        with patch("agent_v4.skills_resource.excavate_nearby_ore", return_value=directed) as dig, patch("agent_v4.skills_resource._navigate") as nav:
            result = gather_block(mc, obs, {"block_types":["iron_ore"],"count":1,"radius":8})
        dig.assert_called_once()
        nav.assert_not_called()
        self.assertEqual(dig.call_args.kwargs["radius"], 8)
        self.assertIn("deepslate_iron_ore", dig.call_args.args[2])
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["progress"]["goal_met"])
        self.assertEqual(result["progress"]["status"], "partial")
        self.assertEqual(result["progress"]["target_pos"], list(mc.ore))


if __name__ == "__main__":
    unittest.main()
