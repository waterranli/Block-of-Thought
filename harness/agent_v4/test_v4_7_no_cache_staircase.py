"""V4.7 non-cache improvements: route continuity, return, and preparation."""
from __future__ import annotations

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_v4.obs_builder import build_compact_state
from agent_v4.policy import POLICY_SYSTEM
from agent_v4.runner import AgentV4Runner
from agent_v4.shaft_route import (
    shaft_for, return_targets, verify_shaft_stance)
from agent_v4.skills_resource import mine_down, smelt_item
from agent_v4.skills_world import explore_move
from agent_v4.test_b3_skills_resource import FakeMC, obs


class ShaftTests(unittest.TestCase):
    def test_consecutive_mining_keeps_direction_despite_new_yaw(self):
        mc = FakeMC({"stone_pickaxe": 1})
        first = mine_down(mc, obs(), {"target_y": 55, "steps": 2})
        self.assertTrue(first["ok"], first)
        route = shaft_for(mc)
        self.assertEqual(route["entry_pos"], [0, 64, 0])
        initial_dir = route["direction"][:]
        later = {"player": {"pos": mc.pos[:], "yaw": 3.14159}}
        second = mine_down(mc, later, {"target_y": 55, "steps": 1})
        self.assertTrue(second["ok"], second)
        self.assertEqual(shaft_for(mc)["direction"], initial_dir)
        self.assertEqual(len(shaft_for(mc)["waypoints"]), 4)
        self.assertEqual([p[1] for p in shaft_for(mc)["waypoints"]],
                         [64, 63, 62, 61])
        self.assertEqual(shaft_for(mc)["waypoints"][-1][1], 61)
        self.assertEqual([p[1] for p in return_targets(mc, mc.pos)],
                         [62, 63, 64])

    def test_offset_from_stair_bottom_returns_to_bottom_before_ascending(self):
        mc = FakeMC({"stone_pickaxe": 1})
        result = mine_down(mc, obs(), {"target_y": 55, "steps": 2})
        self.assertTrue(result["ok"], result)
        bottom = shaft_for(mc)["waypoints"][-1][:]
        displaced = [bottom[0] - 2, bottom[1], bottom[2]]
        targets = return_targets(mc, displaced)
        self.assertEqual(targets[0], bottom)
        self.assertEqual(targets[-1], [0, 64, 0])

    def test_route_survives_reconnect_and_death_but_revokes_old_access(self):
        with TemporaryDirectory() as temp:
            route_file = Path(temp) / "shaft.json"
            mc = FakeMC({"stone_pickaxe": 1})
            mc._agent_v4_shaft_route_file = route_file
            self.assertTrue(mine_down(mc, obs(), {"target_y": 55, "steps": 2})["ok"])
            saved = shaft_for(mc)["waypoints"][:]
            self.assertTrue(route_file.is_file())
            reconnected = FakeMC({"stone_pickaxe": 1})
            reconnected._agent_v4_shaft_route_file = route_file
            self.assertEqual(shaft_for(reconnected)["waypoints"], saved)
            self.assertEqual(shaft_for(reconnected)["verification"], "needs_recheck")
            self.assertEqual(return_targets(reconnected, mc.pos), [])
            AgentV4Runner(reconnected, object(), None)._invalidate()
            self.assertTrue(route_file.exists())
            self.assertEqual(shaft_for(reconnected)["waypoints"], saved)
            self.assertEqual(shaft_for(reconnected)["verification"], "needs_recheck")

    def test_turns_only_ninety_and_walks_back_via_waypoints(self):
        mc = FakeMC({"stone_pickaxe": 1})
        first = mine_down(mc, obs(), {"target_y": 55, "steps": 1})
        self.assertTrue(first["ok"], first)
        initial_dir = shaft_for(mc)["direction"][:]
        # A new water source lies directly ahead, but neither side is wet.
        current = mc.pos[:]
        hazard = (int(current[0]) + initial_dir[0], int(current[1]) - 1,
                  int(current[2]) + initial_dir[1])
        mc.get_blocks[hazard] = "water"
        second = mine_down(mc, {"player": {"pos": current, "yaw": 0}},
                           {"target_y": 55, "steps": 1})
        self.assertTrue(second["ok"], second)
        turned = shaft_for(mc)["direction"]
        self.assertEqual(sum(a * b for a, b in zip(initial_dir, turned)), 0)
        self.assertEqual(len(shaft_for(mc)["waypoints"]), 3)
        targets = return_targets(mc, mc.pos)
        self.assertEqual(len(targets), 2)
        before = len(mc.calls)
        up = explore_move(mc, {"player": {"pos": mc.pos[:]}},
                          {"direction": "up"})
        self.assertTrue(up["ok"], up)
        self.assertTrue(up["progress"]["shaft_return"])
        self.assertEqual(up["progress"]["entry_pos"], [0, 64, 0])
        requests = [body for endpoint, body, _ in mc.calls[before:]
                    if endpoint == "/move_to"]
        self.assertEqual([(r["x"], r["y"], r["z"]) for r in requests],
                         [tuple(p) for p in targets])

    def test_death_preserves_geography_but_invalidates_access(self):
        mc = FakeMC({"stone_pickaxe": 1})
        mine_down(mc, obs(), {"target_y": 55, "steps": 1})
        self.assertIsNotNone(shaft_for(mc))
        AgentV4Runner(mc, object(), None)._invalidate()
        self.assertEqual(shaft_for(mc)["verification"], "needs_recheck")
        self.assertEqual(return_targets(mc, mc.pos), [])

    def test_recovery_checks_stance_and_clearance_before_route_reuse(self):
        class Client:
            def __init__(self, mc):
                self.mc = mc
            def call(self, path, body):
                return self.mc.call(path, body)["result"]

        mc = FakeMC({"stone_pickaxe": 1})
        mine_down(mc, obs(), {"target_y": 55, "steps": 2})
        AgentV4Runner(mc, object(), None)._invalidate()
        here = mc.pos[:]
        feet = (int(here[0]), int(here[1]), int(here[2]))
        above = (int(here[0]), int(here[1]) + 1, int(here[2]))
        mc.get_blocks[feet] = "air"
        mc.get_blocks[above] = "stone"
        self.assertFalse(verify_shaft_stance(mc, here, "overworld", Client(mc)))
        self.assertEqual(return_targets(mc, here), [])
        mc.get_blocks[above] = "air"
        self.assertTrue(verify_shaft_stance(mc, here, "overworld", Client(mc)))
        self.assertEqual(return_targets(mc, here)[-1], [0, 64, 0])

    def test_dimension_routes_are_partitioned_not_discarded(self):
        from agent_v4.shaft_route import ensure_shaft
        mc = FakeMC()
        route = ensure_shaft(mc, [0, 64, 0], "overworld")
        route["waypoints"].append([1, 63, 0])
        route["direction"] = [1, 0]
        other = ensure_shaft(mc, [10, 70, 10], "the_nether")
        self.assertEqual(other["entry_pos"], [10, 70, 10])
        old = ensure_shaft(mc, [1, 63, 0], "overworld")
        self.assertEqual(old["entry_pos"], [0, 64, 0])
        self.assertEqual(old["waypoints"][-1], [1, 63, 0])
        self.assertEqual(old["verification"], "needs_recheck")

    def test_persisted_underground_pocket_roof_is_not_misread_as_vertical_shaft(self):
        from agent_v4.shelter import _emergency_marker
        with TemporaryDirectory() as folder:
            marker_file = Path(folder) / "shelter.json"
            marker_file.write_text(json.dumps({
                "pos": [4, 52, 7], "root": [4, 52, 7],
                "roof": [4, 54, 7], "surface_y": 52,
                "kind": "pocket", "sealed": True,
                "cells": [[4, 52, 7]], "phase": "work"}))
            mc = FakeMC()
            mc._agent_v4_shelter_file = marker_file
            self.assertEqual(_emergency_marker(mc)["kind"], "pocket")


class PreparationTests(unittest.TestCase):
    def test_surface_readiness_is_fact_based_not_a_cache(self):
        class World:
            def call(self, *args, **kwargs):
                return {"result": {"advancements": []}}

        mc = World()
        raw = {"player": {"pos": [0, 64, 0], "time_of_day": 2000},
               "inventory": {"stone_pickaxe": 1, "stone_axe": 1,
                             "oak_log": 6, "bread": 4}}
        state = build_compact_state(mc, raw, [], {}, [], None, 1)
        self.assertTrue(state["player"]["mine_preparation"]["ready"])
        raw["inventory"]["bread"] = 1
        state = build_compact_state(mc, raw, [], {}, [], None, 2)
        self.assertEqual(state["player"]["mine_preparation"]["missing"], ["food"])
        self.assertIn("不主动采挖或熔炼铜矿", POLICY_SYSTEM)

    def test_smelting_rechecks_safety_between_gui_polls(self):
        mc = FakeMC({"raw_iron": 2, "coal": 1},
                    [{"name": "furnace", "pos": [1, 64, 0], "dist": 1}])
        mc.smelt_enabled = True
        mc.smelt_ready_after = 3
        safety, sleeps = [], []
        with patch("agent_v4.skills_resource.time.sleep",
                   side_effect=lambda seconds: sleeps.append(seconds)):
            result = smelt_item(mc, obs(), {"input_item": "raw_iron", "count": 2},
                                reflex_cb=lambda: safety.append(True) or [])
        self.assertTrue(result["ok"], result)
        self.assertGreaterEqual(len(safety), 4)
        self.assertEqual(sleeps, [2.5, 2.5])
        self.assertEqual(result["progress"]["wait_polls"], 2)


if __name__ == "__main__":
    unittest.main()
