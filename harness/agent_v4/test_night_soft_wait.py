"""Risk-bounded underground overnight waiting; never a hard night exit ban."""
import unittest

from agent_v4.shelter import should_wait_underground_night


class CoverWorld:
    base = "https://example.test/api/v1"

    def __init__(self):
        self.calls = 0
        self.roof = True

    def call(self, endpoint, payload=None, method="POST"):
        self.calls += 1
        return {"result": {"name": "stone" if self.roof else "air"}}


def raw(**player_updates):
    player = {"pos": [8.5, 70, -6090.5], "time_of_day": 19000,
              "dimension": "overworld", "health": 18, "in_water": False}
    player.update(player_updates)
    return {"player": player, "nearby_entities": []}


class NightSoftWaitTests(unittest.TestCase):
    def test_wait_under_real_roof_and_cache_block_reads(self):
        mc = CoverWorld()
        state = raw()
        self.assertTrue(should_wait_underground_night(mc, state, []))
        self.assertTrue(should_wait_underground_night(mc, state, []))
        self.assertEqual(mc.calls, 1)

    def test_danger_water_or_daylight_enables_immediate_action(self):
        mc = CoverWorld()
        state = raw()
        state["nearby_entities"] = [
            {"name": "creeper", "type": "hostile", "dist": 4.5}]
        self.assertFalse(should_wait_underground_night(mc, state, []))
        self.assertFalse(should_wait_underground_night(mc, raw(in_water=True), []))
        self.assertFalse(should_wait_underground_night(mc, raw(time_of_day=3000), []))
        self.assertFalse(should_wait_underground_night(mc, raw(), [{"kind": "hostile_retreat"}]))

    def test_no_roof_never_forces_waiting(self):
        mc = CoverWorld()
        mc.roof = False
        self.assertFalse(should_wait_underground_night(mc, raw(), []))


if __name__ == "__main__":
    unittest.main()
