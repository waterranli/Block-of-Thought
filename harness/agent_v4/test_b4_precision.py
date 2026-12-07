"""Regressions from the 13:15/13:29/13:38 live gate traces."""
import time
import unittest

from agent_v4.obs_builder import build_compact_state
from agent_v4.reflex import ReflexController
from agent_v4.schema import detect_stuck_warning
from agent_v4.skills_world import combat_engage
from agent_v4.test_b2_world import FakeMinecraft, mob, obs


class PrecisionFixTests(unittest.TestCase):
    def test_surface_water_with_low_trusted_air_triggers_rescue(self):
        mc = FakeMinecraft()
        state = obs()
        state["player"].update({"in_water": True, "submerged": False,
                                "oxygen": 5, "food": 20, "health": 20})
        _, events = ReflexController(refresh=False).tick(mc, state)
        self.assertTrue(any(e.get("kind") == "drowning_rescue" for e in events))
        self.assertNotIn("/move_to", mc.paths())

    def test_failed_attack_cools_entity_for_sixty_seconds(self):
        mc = FakeMinecraft(answers={
            "/attack": {"ok": True, "result": {"hits": 0, "killed": False}}
        })
        state = obs(entities=[mob("zombie", 7, 4)])
        first = combat_engage(mc, state, {"entity_id": 7})
        self.assertEqual(first["error"], "action_unverified")
        self.assertGreater(mc.unreachable_entities[7], time.monotonic() + 50)
        second = combat_engage(mc, state, {"entity_id": 7})
        self.assertEqual(second["error"], "blocked_or_unreachable")
        self.assertEqual(mc.paths().count("/attack"), 1)
        mc.unreachable_entities[7] = time.monotonic() - 1
        combat_engage(mc, state, {"entity_id": 7})
        self.assertEqual(mc.paths().count("/attack"), 2)

    def test_unreachable_mob_filtered_from_compact_observation(self):
        mc = FakeMinecraft()
        mc.unreachable_entities = {7: time.monotonic() + 60}
        raw = obs(entities=[mob("zombie", 7, 4), mob("skeleton", 8, 5)])
        state = build_compact_state(mc, raw, [], {}, [], None, 1)
        ids = [e["id"] for e in state["nearby"]["entities"]]
        self.assertNotIn(7, ids)
        self.assertIn(8, ids)

    def test_spatial_stall_detected_despite_successful_tiny_moves(self):
        steps = [{"skill": "explore_move" if i % 2 else "combat_engage",
                  "ok": True, "progress": {"moved": 2},
                  "checkpoint": {"pos": [i % 3, 54, i % 2],
                                 "items": 12, "advancements": 2}}
                 for i in range(6)]
        self.assertIn("空间卡死", detect_stuck_warning(steps))
        steps[-1]["checkpoint"]["items"] = 13
        self.assertIsNone(detect_stuck_warning(steps))


if __name__ == "__main__":
    unittest.main()
