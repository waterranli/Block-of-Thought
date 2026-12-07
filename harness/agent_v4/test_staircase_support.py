"""A mined-away stair footing must be safely repaired before climbing."""
import unittest

from harness.agent_v4.staircase import ascend_staircase


class FakeClient:
    def __init__(self):
        self.blocks = {(1, -1, 0): "stone", (0, 2, 0): "air"}
        for y in (0, 1, 2, 3):
            self.blocks[(1, y, 0)] = "air"
        self.calls = []

    def call(self, name, body=None, **_):
        self.calls.append((name, body))
        if name == "/get_block":
            key = tuple(body["pos"])
            return {"result": {"name": self.blocks.get(key, "lava")}}
        if name == "/place":
            key = body["x"], body["y"], body["z"]
            self.blocks[key] = body["item"]
            return {"result": {"placed": True}}
        if name == "/move_to":
            return {"result": {"pos": [1.5, 1, 0.5]}}
        return {"result": {}}


class FakeCache:
    def position(self, _):
        pass


class StaircaseSupportTests(unittest.TestCase):
    def test_no_pickaxe_soil_wall_can_be_dug_to_escape(self):
        class SoilPit(FakeClient):
            def __init__(self, wall):
                super().__init__()
                self.blocks[(1, 0, 0)] = wall
                self.blocks[(1, 1, 0)] = wall
                self.blocks[(1, 2, 0)] = "air"
                self.blocks[(1, 3, 0)] = "air"

            def call(self, name, body=None, **kwargs):
                if name == "/dig":
                    self.calls.append((name, body))
                    self.blocks[tuple(body["pos"])] = "air"
                    return {"result": {"dug": True}}
                return super().call(name, body, **kwargs)

        soil = SoilPit("dirt")
        climbed = ascend_staircase(soil, [0.5, 0, 0.5], 1, {}, FakeCache(), None,
                                   max_steps=1, allow_hand_dig=True, hand_soil_only=True)
        self.assertTrue(climbed["ok"], climbed)
        self.assertEqual(climbed["status"], "completed")
        self.assertEqual(climbed["dug_blocks"], 1)
        self.assertEqual(soil.blocks[(1, 1, 0)], "air")

        stone = SoilPit("stone")
        blocked = ascend_staircase(stone, [0.5, 0, 0.5], 1, {}, FakeCache(), None,
                                   max_steps=1, allow_hand_dig=True, hand_soil_only=True)
        self.assertFalse(blocked["ok"])
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(blocked["error"], "need_better_tool")
        self.assertFalse(any(name == "/dig" for name, _ in stone.calls))

    def test_repair_missing_footing_then_ascend(self):
        client = FakeClient()
        result = ascend_staircase(client, [0.5, 0, 0.5], 1,
                                  {"stone_pickaxe": 1, "dirt": 1},
                                  FakeCache(), None, max_steps=1)
        self.assertTrue(result["ok"])
        self.assertEqual(result["placed_supports"], 1)
        self.assertEqual(result["y_to"], 1)
        self.assertEqual(client.blocks[(1, 0, 0)], "dirt")

    def test_refuse_air_footing_without_support_blocks(self):
        client = FakeClient()
        result = ascend_staircase(client, [0.5, 0, 0.5], 1,
                                  {"stone_pickaxe": 1}, FakeCache(), None, max_steps=1)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "blocked_or_unreachable")
        self.assertFalse(any(name == "/move_to" for name, _ in client.calls))


if __name__ == "__main__":
    unittest.main()
