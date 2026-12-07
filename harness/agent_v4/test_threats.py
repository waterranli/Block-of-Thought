"""Offline LOS safety regressions; never connect to a Minecraft server."""
import time
import unittest

from agent_v4.obs_builder import build_compact_state
from agent_v4.reachability import cache_for
from agent_v4.reflex import ReflexController
from agent_v4.schema import validate_compact_state
from agent_v4.threats import assess_threats


class BlocksMC:
    def __init__(self, walls=(), fail=False):
        self.walls = set(walls)
        self.fail = fail
        self.calls = []
        self._agent_v4_adv_cache = {"inventory": (), "completed": set()}

    def call(self, path, body=None, *, method="POST"):
        self.calls.append((path, body))
        if path == "/get_block":
            if self.fail:
                raise RuntimeError("simulated get_block outage")
            return {"ok": True, "result": {
                "name": "stone" if tuple(body["pos"]) in self.walls else "air"}}
        return {"ok": True, "result": {}}

    def paths(self):
        return [path for path, _ in self.calls]


def seen(name="zombie", distance=5, ident=7, *, x=None):
    return {"id": ident, "name": name, "type": "hostile", "dist": distance,
            "pos": [distance if x is None else x, 64, 0]}


def observation(*entities, events=None):
    return {"player": {"pos": [0, 64, 0], "health": 20, "food": 20,
                       "submerged": False, "on_fire": False, "in_lava": False},
            "inventory": {"iron_sword": 1}, "nearby_entities": list(entities),
            "recent_events": events or []}


WALLS = {(x, y, 0) for x in (2, 3) for y in (64, 65)}


class ThreatTests(unittest.TestCase):
    def test_double_wall_zombie_watch_and_no_mining_interrupt(self):
        mc = BlocksMC(WALLS)
        raw = observation(seen())
        report = assess_threats(mc, raw)
        self.assertEqual(report["level"], "watch")
        self.assertFalse(report["watched_hostiles"][0]["exposed"])
        _, events = ReflexController(refresh=False).tick(mc, raw)
        self.assertNotIn("/attack", mc.paths())
        self.assertNotIn("/move_to", mc.paths())
        self.assertFalse(any(e["kind"] in {"hostile_retreat", "hostile_attack"}
                             for e in events))
        probes = mc.paths().count("/get_block")
        state = build_compact_state(mc, raw, [], {}, [], None, 0)
        self.assertEqual(mc.paths().count("/get_block"), probes)
        self.assertFalse(state["nearby"]["entities"][0]["exposed"])
        self.assertIsNone(validate_compact_state(state))

    def test_visible_threat_does_not_extend_reflex_melee_reach(self):
        for enemy, dist in (("zombie", 5), ("skeleton", 12)):
            with self.subTest(enemy=enemy):
                mc = BlocksMC()
                raw = observation(seen(enemy, dist))
                self.assertEqual(assess_threats(mc, raw)["level"], "immediate")
                self.assertTrue(assess_threats(mc, raw)["immediate_hostiles"][0]["exposed"])
                _, events = ReflexController(refresh=False).tick(mc, raw)
                self.assertNotIn("/attack", mc.paths())
                self.assertTrue(any(e["kind"] == "hostile_outside_melee_reach"
                                    for e in events), events)
        mc = BlocksMC()
        ReflexController(refresh=False).tick(mc, observation(seen("zombie", 2.5)))
        self.assertIn("/attack", mc.paths())

    def test_wall_ignore_hostiles_always_immediate(self):
        for name in ("vex", "warden", "evoker"):
            with self.subTest(name=name):
                mc = BlocksMC(WALLS)
                self.assertEqual(assess_threats(mc, observation(seen(name, 6)))["level"], "immediate")
                self.assertEqual(mc.paths().count("/get_block"), 0)

    def test_vertical_wall_occlusion_preserves_recent_hurt_without_false_threat(self):
        # A deep cave skeleton behind solid terrain must not interrupt a
        # surface action. The same skeleton with an open ray is a real threat.
        mob = {"id": 91, "name": "skeleton", "type": "hostile", "dist": 8,
               "pos": [4, 58, 0]}
        wall = {(2, y, 0) for y in range(57, 67)}
        hidden = BlocksMC(wall)
        raw = observation(mob)
        report = assess_threats(hidden, raw)
        self.assertEqual(report["level"], "watch", report)
        _, events = ReflexController(refresh=False).tick(hidden, raw)
        self.assertNotIn("/attack", hidden.paths())
        self.assertNotIn("/move_to", hidden.paths())
        self.assertFalse(any(e["kind"] == "hostile_retreat" for e in events))
        raw["recent_events"] = [{"type": "hurt", "t": int(time.time() * 1000)}]
        report = assess_threats(hidden, raw)
        self.assertTrue(report["recent_hurt"])
        self.assertEqual(report["immediate_hostiles"], [])
        self.assertEqual(assess_threats(BlocksMC(), observation(mob))["level"], "immediate")

    def test_duplicate_out_of_melee_reach_notice_is_throttled_but_retains_target_change(self):
        mc = BlocksMC()
        reflex = ReflexController(refresh=False)
        raw = observation(seen("skeleton", 8, 92))
        _, first = reflex.tick(mc, raw)
        _, repeated = reflex.tick(mc, raw)
        self.assertIn("hostile_outside_melee_reach", [e["kind"] for e in first])
        self.assertNotIn("hostile_outside_melee_reach", [e["kind"] for e in repeated])
        raw = observation(seen("skeleton", 8, 93))
        _, changed = reflex.tick(mc, raw)
        self.assertIn("hostile_outside_melee_reach", [e["kind"] for e in changed])

    def test_budget_and_cache_with_dense_hostiles(self):
        mobs = [seen("zombie", 4 + i / 10, i) for i in range(8)]
        mc = BlocksMC()
        report = assess_threats(mc, observation(*mobs), max_probes=28)
        self.assertLessEqual(report["probes_used"], 28)
        self.assertEqual(mc.paths().count("/get_block"), report["probes_used"])
        self.assertEqual(len(report["immediate_hostiles"] + report["watched_hostiles"]), 8)
        self.assertLessEqual(sum(e["exposed"] for e in report["immediate_hostiles"]), 4)

    def test_timeout_missing_geometry_and_api_errors_fall_back(self):
        for mc, kwargs in ((BlocksMC(), {"timeout_ms": 0}),
                           (BlocksMC(), {"max_probes": 0}),
                           (BlocksMC(fail=True), {})):
            with self.subTest(kwargs=kwargs, failed=mc.fail):
                report = assess_threats(mc, observation(seen()), **kwargs)
                self.assertEqual(report["level"], "watch")
                self.assertLessEqual(report["probes_used"], 28)
                self.assertFalse(report["watched_hostiles"][0]["exposed"])
        # Only very close mobs are conservatively immediate when geometry is unknown.
        mc = BlocksMC(fail=True)
        self.assertEqual(assess_threats(mc, observation(seen(distance=2.5)))["level"], "immediate")

    def test_recent_hurt_without_visible_mobs_alerts_once(self):
        mc = BlocksMC()
        raw = observation(events=[{"type": "hurt", "t": int(time.time() * 1000)}])
        report = assess_threats(mc, raw)
        self.assertTrue(report["recent_hurt"])
        self.assertEqual(report["level"], "immediate")
        self.assertEqual(report["immediate_hostiles"], [])
        _, events = ReflexController(refresh=False).tick(mc, raw)
        self.assertIn("recent_hurt_alert", [e["kind"] for e in events])
        self.assertNotIn("/attack", mc.paths())
        self.assertNotIn("/move_to", mc.paths())
        stale = observation(events=[{"kind": "hurt", "t": int((time.time()-3) * 1000)}])
        self.assertEqual(assess_threats(mc, stale)["level"], "none")

    def test_unreachable_entity_is_filtered_before_probe(self):
        mc = BlocksMC()
        cache_for(mc, [0, 64, 0]).mark_entity(7)
        report = assess_threats(mc, observation(seen()))
        self.assertEqual(report["level"], "none")
        self.assertEqual(report["probes_used"], 0)


if __name__ == "__main__":
    unittest.main()
