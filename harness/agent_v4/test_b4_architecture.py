"""Offline boundary tests for the post-Gate1 B4 architecture."""
import unittest

from agent_v4.reachability import UnreachableCache, cache_for
from agent_v4.obs_builder import build_compact_state
from agent_v4.skills_resource import craft_chain, mine_down


class Clock:
    def __init__(self): self.value = 100.
    def __call__(self): return self.value


class ResourceMC:
    def __init__(self):
        self.p = [0., 35., 0.]
        self.dug = set()
        self.calls = []
        self.planks = False
        self.no_stone = False

    def call(self, endpoint, body=None, method="POST"):
        self.calls.append((endpoint, body))
        if endpoint == "/inventory":
            stock = ([{"name": "jungle_planks", "count": 4}]
                     if self.planks else ([{"name": "cobblestone", "count": 3},
                                            {"name": "wooden_pickaxe", "count": 1}]
                                           if self.no_stone else
                                           [{"name": "stone_pickaxe", "count": 1},
                                            {"name": "furnace", "count": 1}]))
            return {"ok": True, "result": {"items": stock}}
        if endpoint == "/get_block":
            x, y, z = body["pos"]
            name = "air" if (x, y, z) in self.dug else "stone"
            return {"ok": True, "result": {"name": name}}
        if endpoint == "/dig":
            self.dug.add(tuple(body["pos"]))
        if endpoint == "/move_to":
            self.p = [body["x"] + .5, body["y"], body["z"] + .5]
            return {"ok": True, "result": {"pos": list(self.p)}}
        if endpoint == "/find_blocks":
            return {"ok": True, "result": {"blocks": [
                {"name": "iron_ore", "pos": [4, 35, 0], "dist": 4}]}}
        return {"ok": True, "result": {}}


class ReachabilityAndMiningTests(unittest.TestCase):
    def test_ttl_and_twelve_block_movement(self):
        clock = Clock()
        cache = UnreachableCache(clock=clock)
        cache.position([0, 64, 0])
        cache.mark_entity(7)
        cache.mark_block("iron_ore", [3, 35, 0])
        self.assertTrue(cache.entity_blocked(7))
        self.assertTrue(cache.block_blocked("iron_ore", [3, 35, 0]))
        clock.value += 61
        self.assertFalse(cache.entity_blocked(7))
        self.assertFalse(cache.block_blocked("iron_ore", [3, 35, 0]))
        cache.mark_entity(8)
        cache.position([13, 64, 0])
        self.assertFalse(cache.entity_blocked(8))

    def test_short_entity_cooldown_expires_at_twenty_seconds(self):
        clock = Clock()
        cache = UnreachableCache(clock=clock)
        cache.mark_entity(19, ttl=20)
        clock.value += 19
        self.assertTrue(cache.entity_blocked(19))
        clock.value += 2
        self.assertFalse(cache.entity_blocked(19))

    def test_death_reset(self):
        class MC: pass
        mc = MC()
        cache = cache_for(mc, [0, 64, 0])
        cache.mark_entity(7)
        cache.reset()
        self.assertFalse(cache.entity_blocked(7))

    def test_planks_alias_selects_existing_wood(self):
        mc = ResourceMC()
        mc.planks = True
        out = craft_chain(mc, {"inventory": []}, {"item": "planks", "count": 4})
        self.assertTrue(out["ok"])
        self.assertEqual(out["progress"]["resolved_alias"], "jungle_planks")

    def test_wooden_pick_cannot_descend_after_cobblestone_ready(self):
        mc = ResourceMC()
        mc.no_stone = True
        obs = {"player": {"pos": [0, 54, 0], "submerged": False}}
        out = mine_down(mc, obs, {"target_y": 32, "steps": 6})
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "need_better_tool")
        self.assertFalse(any(ep == "/dig" for ep, _ in mc.calls))

    def test_horizontal_tunnel_at_ore_depth(self):
        mc = ResourceMC()
        obs = {"player": {"pos": list(mc.p), "submerged": False}}
        out = mine_down(mc, obs, {"target_y": 35, "steps": 4})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["progress"]["mode"], "horizontal_tunnel")
        self.assertGreaterEqual(out["progress"]["steps_completed"], 1)
        self.assertIn("iron_ore", out["progress"]["discovered_ores"])

    def test_underground_scan_and_block_filter(self):
        mc = ResourceMC()
        mc._agent_v4_adv_cache = {"completed": set()}
        raw = {"player": {"pos": [0, 35, 0], "dimension": "overworld"},
               "inventory": [], "nearby_entities": [],
               "visible_blocks": [{"name":"stone","pos":[0,y,0]} for y in (37,38,39)]}
        state = build_compact_state(mc, raw, [], {}, [], None, 0)
        self.assertIn("iron_ore", state["nearby"]["blocks"])
        cache_for(mc).mark_block("iron_ore", [4, 35, 0])
        state = build_compact_state(mc, raw, [], {}, [], None, 1)
        self.assertNotIn("iron_ore", state["nearby"]["blocks"])


if __name__ == "__main__":
    unittest.main()
