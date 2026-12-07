"""Safety invariants for a recorded stair made from valuable ore."""
import unittest

from agent_v4.shaft_route import ensure_shaft, note_stair, shaft_for
from agent_v4.skills_world import interact_world
from agent_v4.skills_resource import gather_block
from agent_v4.test_navigation import World


class SupportWorld(World):
    def __init__(self, *, filler=True, drop=True, place=True, side=True):
        blocks = {(1, 64, 0): "iron_ore",
                  (0, 64, 0): "stone" if side else "lava"}
        super().__init__(pos=(1.5, 65, .5), blocks=blocks)
        self.has_filler = filler
        self.drop_available = drop
        self.place_works = place
        self.picked = False
        ensure_shaft(self, [0, 66, 0], "overworld", surface_entry=True)
        note_stair(self, [0, 66, 0], [1, 65, 0], (1, 0))

    def call(self, path, body=None, **kwargs):
        if path == "/find_blocks":
            self.calls.append((path, body))
            return {"result": {"blocks": [
                {"name": "iron_ore", "pos": [1, 64, 0]}]}}
        if path == "/inventory":
            self.calls.append((path, body))
            items = [{"name": "stone_pickaxe", "count": 1}]
            if self.has_filler:
                items.append({"name": "cobblestone", "count": 3})
            if self.picked:
                items.append({"name": "raw_iron", "count": 1})
            return {"result": {"items": items}}
        if path == "/dig":
            out = super().call(path, body, **kwargs)
            if self.drop_available:
                self.picked = True
            return out
        if path == "/place":
            placed = {**body, "pos": [body["x"], body["y"], body["z"]]}
            if not self.place_works:
                self.calls.append((path, placed))
                return {"result": {"placed": True}}
            return super().call(path, placed, **kwargs)
        return super().call(path, body, **kwargs)

    def mine(self):
        return interact_world(self, {
            "player": {"pos": self.pos[:], "dimension": "overworld"},
            "inventory": {"stone_pickaxe": 1, "cobblestone": 3}},
            {"action": "dig", "pos": [1, 64, 0]})


class SupportOreTests(unittest.TestCase):
    def test_walk_side_collect_then_refill_verified_stair(self):
        world = SupportWorld()
        result = world.mine()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"]["safe_stand"], [0, 65, 0])
        self.assertTrue(result["progress"]["pickup_verified"])
        self.assertTrue(result["progress"]["support_restored"])
        self.assertIsNone(result["progress"]["breach_pos"])
        self.assertEqual(result["progress"]["gained"], {"raw_iron": 1})
        self.assertEqual(world.blocks[(1, 64, 0)], "cobblestone")
        self.assertEqual(shaft_for(world)["waypoints"][-1], [1, 65, 0])
        self.assertEqual(shaft_for(world)["verification"], "needs_recheck")
        writes = [path for path, _ in world.calls if path in ("/dig", "/place")]
        self.assertEqual(writes, ["/dig", "/place"])

    def test_missing_filler_never_digs_the_route_support(self):
        world = SupportWorld(filler=False)
        result = world.mine()
        self.assertFalse(result["ok"])
        self.assertEqual(result["progress"]["detail"], "support_ore_filler_unavailable")
        self.assertFalse(any(path == "/dig" for path, _ in world.calls))

    def test_no_safe_side_stand_leaves_support_intact(self):
        world = SupportWorld(side=False)
        result = world.mine()
        self.assertFalse(result["ok"])
        self.assertEqual(result["progress"]["detail"], "support_ore_no_safe_side_stand")
        self.assertFalse(any(path == "/dig" for path, _ in world.calls))

    def test_drop_not_collected_keeps_gap_visible_and_does_not_bury_item(self):
        world = SupportWorld(drop=False)
        result = world.mine()
        self.assertFalse(result["ok"])
        self.assertEqual(result["progress"]["breach_pos"], [1, 64, 0])
        self.assertFalse(result["progress"]["pickup_verified"])
        self.assertFalse(any(path == "/place" for path, _ in world.calls))

    def test_false_place_success_does_not_claim_restored_support(self):
        world = SupportWorld(place=False)
        result = world.mine()
        self.assertFalse(result["ok"])
        self.assertEqual(result["progress"]["detail"], "support_ore_refill_unverified")
        self.assertFalse(result["progress"]["support_restored"])
        self.assertEqual(result["progress"]["breach_pos"], [1, 64, 0])

    def test_non_ore_protected_stair_cannot_be_dug_directly(self):
        world = SupportWorld()
        world.blocks[(1, 64, 0)] = "stone"
        result = world.mine()
        self.assertFalse(result["ok"])
        self.assertEqual(result["progress"]["detail"], "protected_route_support")
        self.assertFalse(any(path == "/dig" for path, _ in world.calls))

    def test_gather_block_uses_same_verified_support_transaction(self):
        world = SupportWorld()
        result = gather_block(world, {
            "player": {"pos": world.pos[:], "underground": True,
                       "dimension": "overworld"},
            "inventory": {"stone_pickaxe": 1, "cobblestone": 3}},
            {"block_types": ["iron_ore"], "count": 1, "radius": 6})
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["progress"]["support_ore"]["support_restored"])
        self.assertEqual(result["progress"]["gained"], {"raw_iron": 1})

    def test_gather_does_not_dig_without_safe_support_material(self):
        world = SupportWorld(filler=False)
        result = gather_block(world, {
            "player": {"pos": world.pos[:], "underground": True},
            "inventory": {"stone_pickaxe": 1}},
            {"block_types": ["iron_ore"], "count": 1, "radius": 6})
        self.assertFalse(result["ok"])
        self.assertEqual(result["progress"]["support_ore"]["detail"],
                         "support_ore_filler_unavailable")
        self.assertFalse(any(path == "/dig" for path, _ in world.calls))


if __name__ == "__main__":
    unittest.main()
