"""V5 advisory survival_guide stage progression tests."""
import unittest

from .survival_guide import advancement_bonus, base_status, guide, urgent_supply


class StageGuideTests(unittest.TestCase):
    def _player(self, **extra):
        base = {"pos": [0.5, 68.0, 0.5], "dimension": "overworld",
                "health": 20, "food": 20, "terrain": {"state": "surface"},
                "mobility": {"state": "free"}, "armor": []}
        base.update(extra)
        return base

    def test_wood_and_stone_stages(self):
        s0 = guide(self._player(), {}, ["shelter"])
        self.assertEqual(s0["current_stage"], "initial_resources")
        s1 = guide(self._player(), {"crafting_table": 1, "wooden_pickaxe": 1}, ["shelter"])
        self.assertEqual(s1["current_stage"], "stone_tools")
        self.assertEqual(s1["active_task"]["target"], "stone_pickaxe")

    def test_base_and_food_stage(self):
        self.assertEqual(base_status(None), ["shelter"])
        self.assertEqual(base_status({"home_pos": [0, 68, 0], "home_complete": True,
                                      "stations": {"crafting_table": [1, 68, 0]}}),
                         ["furnace", "chest", "bed", "torch"])
        s = guide(self._player(), {"stone_pickaxe": 1, "stone_axe": 1}, ["shelter"])
        self.assertEqual(s["current_stage"], "mining")

    def test_iron_mining_and_achievements(self):
        inv = {"stone_pickaxe": 1, "stone_axe": 1, "oak_log": 8, "cooked_beef": 8}
        s_mine = guide(self._player(), inv, [])
        self.assertEqual(s_mine["current_stage"], "mining")
        s_iron = guide(self._player(), {**inv, "raw_iron": 4}, [])
        self.assertEqual(s_iron["current_stage"], "iron_development")
        s_done = guide(self._player(armor=["iron_boots"]), {**inv, "iron_pickaxe": 1}, [])
        self.assertEqual(s_done["current_stage"], "achievements")

    def test_water_trapped_and_urgent_supply(self):
        self.assertTrue(urgent_supply(self._player(health=8), {}))
        self.assertEqual(guide(self._player(in_water=True), {}, [])["current_stage"], "return_surface")
        self.assertEqual(guide(self._player(mobility={"state": "trapped"}), {}, [])["current_stage"], "escape_terrain")
        self.assertGreater(advancement_bonus("stone_tools", "minecraft:story/upgrade_tools"), 0)


if __name__ == "__main__":
    unittest.main()
