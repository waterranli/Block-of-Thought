"""Official-run shaft recovery regressions; only simulated world calls."""
import unittest
from unittest.mock import patch
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_v4.shaft_route import (ensure_shaft, note_stair, shaft_for,
                                  nearest_trunk_cell, note_branch,
                                  invalidate_branch_access, return_targets)
from agent_v4.shaft_branch import verify_branch_return
from agent_v4.mine_down import mine_down
from agent_v4.skills_world import explore_move
from agent_v4.test_navigation import World
from agent_v4.shelter_emergency import setup_shelter


class ShaftWorld(World):
    def call(self, path, body=None, **kwargs):
        if path == "/inventory":
            self.calls.append((path, body))
            return {"result": {"items": [
                {"name": "stone_pickaxe", "count": 1},
                {"name": "cobblestone", "count": 8}]}}
        return super().call(path, body, **kwargs)


def recorded_pit():
    world = ShaftWorld(pos=(38.5, 64, -6122.5))
    ensure_shaft(world, [33, 71, -6123], "overworld", surface_entry=True)
    assert note_stair(world, [33, 71, -6123], [38, 66, -6123], (1, 0))
    return world


class ShaftRejoinTests(unittest.TestCase):
    def test_branch_without_existing_main_does_not_invent_connection(self):
        world = ShaftWorld(pos=(38.5, 66, -6122.5))
        result = mine_down(world, world.obs(), {
            "target_y": 65, "steps": 1,
            "branch": True, "direction": "east"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["progress"]["detail"],
                         "branch_requires_verified_main_stair")
        self.assertFalse(any(path in ("/dig", "/place", "/move_to")
                             for path, _ in world.calls))

    def test_explicit_mine_branch_keeps_main_and_checks_reverse_walk(self):
        world = recorded_pit()
        world.pos = [38.5, 66, -6122.5]
        world.blocks[(39, 64, -6123)] = "stone"
        with patch("agent_v4.mine_down._blocks", return_value=[]):
            result = mine_down(world, world.obs(), {
                "target_y": 65, "steps": 1,
                "branch": True, "direction": "east"})
            continued = mine_down(world, world.obs(), {
                "target_y": 64, "steps": 1,
                "branch": True, "direction": "east"})
        self.assertTrue(result["ok"], result)
        self.assertTrue(continued["ok"], continued)
        self.assertTrue(result["progress"]["branch_return_verified"])
        self.assertEqual(result["progress"]["return_anchor"], [38, 66, -6123])
        route = shaft_for(world)
        self.assertEqual(route["entry_pos"], [33, 71, -6123])
        self.assertEqual(route["waypoints"][-1], [38, 66, -6123])
        self.assertEqual(route["branches"][0]["waypoints"],
                         [[39, 65, -6123], [40, 64, -6123]])
        self.assertEqual(return_targets(world, world.pos),
                         [[39, 65, -6123], [38, 66, -6123],
                          [33, 71, -6123]])
        self.assertGreaterEqual(sum(path == "/move_to" for path, _ in world.calls), 3)

    def test_branch_junction_has_verified_reverse_uphill_connection(self):
        world = recorded_pit()
        junction = nearest_trunk_cell(world, [38.5, 66, -6122.5])
        self.assertEqual(junction, [38, 66, -6123])
        world.pos = [39.5, 65, -6122.5]
        outcome = verify_branch_return(
            world, world, [39, 65, -6123], junction,
            {"stone_pickaxe": 1, "cobblestone": 8}, None,
            time.monotonic())
        self.assertEqual(outcome["return_access"], "verified", outcome)
        self.assertTrue(note_branch(world, junction, [38.5, 66, -6122.5],
                                    world.pos, verified=True))
        route = shaft_for(world)
        self.assertEqual(route["entry_pos"], [33, 71, -6123])
        self.assertEqual(route["waypoints"][-1], [38, 66, -6123])
        self.assertEqual(route["branches"][0]["return_anchor"], junction)
        self.assertEqual(return_targets(world, world.pos),
                         [[38, 66, -6123], [33, 71, -6123]])
        # A later write to the junction invalidates the expensive reverse
        # check. Do not quietly claim this branch is still connected.
        invalidate_branch_access(world, [38, 65, -6123])
        self.assertEqual(route["branches"][0]["return_access"]["status"],
                         "needs_recheck")
        self.assertEqual(return_targets(world, world.pos), [])

    def test_branch_reverse_path_failure_is_not_marked_verified(self):
        from harness.shared.core import ServiceError

        world = recorded_pit()
        world.pos = [39.5, 65, -6122.5]
        world.moves = [ServiceError("path_not_found")]
        with patch("agent_v4.shaft_branch.ascend_staircase",
                   return_value={"ok": False, "error": "need_better_tool",
                                 "steps_completed": 0}) as stair:
            outcome = verify_branch_return(
                world, world, [39, 65, -6123], [38, 66, -6123],
                {"cobblestone": 0}, None, time.monotonic())
        self.assertEqual(outcome["return_access"], "unverified", outcome)
        self.assertEqual(outcome["detail"], "need_better_tool")
        self.assertTrue(stair.called)

    def test_official_step_109_rejoins_two_blocks_below_shaft(self):
        world = recorded_pit()

        def stalled(ex, pos, target, dimension):
            world.pos = [37.7, 64, -6122.5]
            return world.pos[:], "shaft_waypoint_unreached", True, {}

        def safe_stair(client, pos, target_y, stock, cache, reflex, **kwargs):
            self.assertEqual(target_y, 66)
            self.assertEqual(kwargs["prefer_dir"], (-1, 0))
            self.assertTrue(stock["cobblestone"] >= 1)
            world.pos[1] = 65
            return {"ok": True, "y_from": 64, "y_to": 65,
                    "steps_completed": 1, "dug_blocks": 0, "error": None}

        with (patch("agent_v4.skills_world._nav_walk", side_effect=stalled),
              patch("agent_v4.shaft_rejoin.ascend_staircase", side_effect=safe_stair)):
            result = explore_move(world, world.obs(),
                                  {"direction": "up", "steps": 4})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"]["navigation_status"], "progress")
        self.assertEqual(result["progress"]["attempted_recovery"], "ascend_staircase")
        self.assertEqual(result["progress"]["target_waypoint"], [38, 66, -6123])
        self.assertEqual(result["progress"]["climbed"], 1)
        self.assertIsNone(result["progress"]["surface_reached"])

    def test_unreachable_stair_does_not_become_false_success(self):
        world = recorded_pit()
        with (patch("agent_v4.skills_world._nav_walk",
                    return_value=([38.5, 64, -6122.5],
                                  "path_not_found", True, {})),
              patch("agent_v4.skills_world._navigate",
                    return_value={"ok": False, "progress": {
                        "navigation_status": "blocked", "to": world.pos[:]}}),
              patch("agent_v4.shaft_rejoin.ascend_staircase",
                    return_value={"ok": False, "error": "need_better_tool",
                                  "y_from": 64, "y_to": 64}) as stair):
            result = explore_move(world, world.obs(),
                                  {"direction": "up", "steps": 4})
        self.assertFalse(result["ok"], result)
        self.assertTrue(stair.called)
        self.assertEqual(result["progress"]["stair_error"], "need_better_tool")
        self.assertEqual(result["progress"]["climbed"], 0)

    def test_lava_stance_never_attempts_to_cut_stair(self):
        class LavaWorld(ShaftWorld):
            def call(self, path, body=None, **kwargs):
                result = super().call(path, body, **kwargs)
                if path == "/status":
                    result["result"]["in_lava"] = True
                return result

        world = LavaWorld(pos=(38.5, 64, -6122.5))
        ensure_shaft(world, [33, 71, -6123], "overworld", surface_entry=True)
        note_stair(world, [33, 71, -6123], [38, 66, -6123], (1, 0))
        with (patch("agent_v4.skills_world._nav_walk",
                    return_value=(world.pos[:], "path_not_found", True, {})),
              patch("agent_v4.skills_world._navigate",
                    return_value={"ok": False, "progress": {
                        "navigation_status": "blocked", "to": world.pos[:]}}),
              patch("agent_v4.shaft_rejoin.ascend_staircase") as stair):
            result = explore_move(world, world.obs(),
                                  {"direction": "up", "steps": 4})
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["progress"]["detail"], "shaft_rejoin_unsafe_stance")
        stair.assert_not_called()

    def test_requested_shelter_never_creates_another_main_shaft_pocket(self):
        world = recorded_pit()
        world.pos = [38.5, 66, -6122.5]
        marker = {"kind": "pocket", "exit_blocks": [[38, 67, -6123]],
                  "owned_plugs": {"[38, 67, -6123]": "cobblestone"}}
        completed = {"ok": True, "skill": "interact_world", "progress": {
            "shelter_sealed": True}, "error": None}
        with (patch("agent_v4.shelter_emergency._emergency_marker",
                    side_effect=[None, marker]),
              patch("agent_v4.shelter_emergency._emergency_burrow",
                    return_value=completed) as burrow):
            result = setup_shelter(world, world.obs(), {})
        self.assertFalse(result["ok"],result)
        self.assertEqual(result["progress"]["shelter_type"], "existing_main_shaft")
        self.assertEqual(result["progress"]["detail"], "return_main_shaft")
        burrow.assert_not_called()
        route = shaft_for(world)
        self.assertFalse(route.get("sealed", False))
        self.assertNotIn("owned_seals", route)

    def test_stale_shaft_cannot_claim_shelter_reuse(self):
        from agent_v4.shaft_route import mark_shaft_needs_recheck
        world = recorded_pit()
        world.pos = [38.5, 66, -6122.5]
        mark_shaft_needs_recheck(world)
        with (patch("agent_v4.shelter_hillside._try_hillside_shelter",
                    return_value=None),
              patch("agent_v4.shelter_emergency._emergency_burrow",
                    return_value={"ok": False, "progress": {}}) as burrow):
            setup_shelter(world, world.obs(), {"prefer_hillside": True})
        burrow.assert_not_called()
        self.assertEqual(shaft_for(world)["verification"], "needs_recheck")

    def test_persisted_branch_does_not_retain_unchecked_reverse_access(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "shaft.json"
            world = ShaftWorld(pos=(38.5, 66, -6122.5))
            world._agent_v4_shaft_route_file = path
            ensure_shaft(world, [33, 71, -6123], "overworld")
            note_stair(world, [33, 71, -6123], [38, 66, -6123], (1, 0))
            note_branch(world, [38, 66, -6123], [38, 66, -6123],
                        [39, 65, -6123], verified=True)
            fresh = ShaftWorld(pos=(39.5, 65, -6122.5))
            fresh._agent_v4_shaft_route_file = path
            route = shaft_for(fresh)
            self.assertEqual(route["deepest_pos"], [38, 66, -6123])
            self.assertEqual(route["verification"], "needs_recheck")
            self.assertEqual(route["branches"][0]["return_access"]["status"],
                             "needs_recheck")
            self.assertEqual(return_targets(fresh, fresh.pos), [])


if __name__ == "__main__":
    unittest.main()
