"""V5.3 non-gather safety, recovery and task-contract regressions.

All clients are in-memory; no Minecraft server, model or admin endpoints.
"""
import unittest
from unittest.mock import patch

from shared.core import Minecraft
from agent_v4.home_memory import new_home
from agent_v4.mining import escape_protection_reason, escape_protected
from agent_v4.schema import parse_skill_call, detect_stuck_warning
from agent_v4.shelter_emergency import emerge_emergency, setup_shelter
from agent_v4.shaft_route import ensure_shaft, note_stair, night_refuge_target
from agent_v4.skills_world import interact_world
from agent_v4.test_v5_1_terrain_agency import TerrainMC, player_obs


def in_home(mc, *, placed=None, door=False):
    home = new_home(mc, [0, 64, 0], "east")
    home["home_complete"] = True
    home["home_secure_now"] = True
    home["placed"] = placed or {}
    if door:
        home["home_door_pos"] = [1, 64, 0]
        home["home_door_installed"] = True
    mc._agent_v4_home_state = home
    return mc


class HomeEscapeSafetyTests(unittest.TestCase):
    def test_recorded_owned_exit_can_open_but_route_support_cannot(self):
        class ExitExecution:
            def __init__(self):
                self.digs = []

            def call(self, path, body=None, method="POST"):
                if path == "/status":
                    return {"pos": [.5, 64, .5], "time_of_day": 1000}
                if path == "/dig":
                    self.digs.append(body["pos"])
                    return {"ok": True}
                raise AssertionError(f"unexpected API call {path}")

            def end(self, ok, progress, error=None):
                return {"ok": ok, "progress": progress, "error": error}

        def test_exit(route_support):
            mc = in_home(TerrainMC())
            mc._agent_v4_emergency_shelter = {
                "phase": "work", "sealed": True, "kind": "pocket",
                "pos": [0, 64, 0], "roof": [0, 66, 0],
                "exit_blocks": [[0, 66, 0]],
                "owned_plugs": {"[0, 66, 0]": "dirt"}}
            if route_support:
                ensure_shaft(mc, [0, 67, 0], "overworld", surface_entry=True)
            ex = ExitExecution()
            with (patch("agent_v4.shelter_emergency.emergency_space", return_value={
                    "root": (0, 64, 0), "walk": {(0, 64, 0)}, "sealed": True}),
                  patch("agent_v4.shelter_emergency._block",
                        side_effect=["dirt"] if route_support else ["dirt", "air"]),
                  patch("agent_v4.shelter_emergency._refuge_stock", return_value={})):
                result = emerge_emergency(ex, mc, {"player": {
                    "pos": [.5, 64, .5], "time_of_day": 1000, "health": 20}},
                    allow_night=True)
            return result, ex.digs

        result, digs = test_exit(False)
        self.assertTrue(result["ok"], result)
        self.assertEqual(digs, [[0, 66, 0]])
        result, digs = test_exit(True)
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["error"], "emergency_exit_changed")
        self.assertEqual(digs, [])

    def test_home_memory_does_not_protect_a_seven_by_seven_box(self):
        mc = in_home(TerrainMC(), placed={"[1, 64, 1]": "cobblestone"})
        for point in ([1, 63, 0], [1, 66, 0], [1, 64, 1], [1, 64, 0], [5, 64, 0]):
            self.assertIsNone(escape_protection_reason(mc, point), point)
            self.assertFalse(escape_protected(mc, point), point)
        self.assertEqual(escape_protection_reason(mc, [0, 63, 0]),
                         "underfoot_support")

    def test_only_verified_main_stair_treads_are_protected(self):
        mc = in_home(TerrainMC())
        ensure_shaft(mc, [0, 65, 0], "overworld", surface_entry=True)
        self.assertTrue(note_stair(mc, [0, 65, 0], [1, 64, 0], (1, 0)))
        self.assertEqual(escape_protection_reason(mc, [1, 63, 0]),
                         "verified_route_support")
        self.assertIsNone(escape_protection_reason(mc, [1, 64, 0]))
        self.assertIsNone(escape_protection_reason(mc, [1, 62, 0]))
        mc._agent_v4_shaft_route["verification"] = "needs_recheck"
        self.assertIsNone(escape_protection_reason(mc, [1, 63, 0]))

    def test_safe_two_high_exit_crosses_protected_ground(self):
        mc = in_home(TerrainMC(obstacle="dirt"))
        result = interact_world(mc, player_obs(),
                                {"action": "clear_passage", "direction": "east"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"]["steps_completed"], 1)
        self.assertEqual(result["progress"]["dug_blocks"], 2)
        self.assertEqual(mc.pos, [1.5, 64, .5])
        # The destination floor is important and never dug.
        self.assertNotIn((1, 63, 0), {
            tuple(body["pos"]) for path, body in mc.calls if path == "/dig"})

    def test_open_air_over_protected_floor_is_traversable(self):
        mc = in_home(TerrainMC(obstacle="air"))
        result = interact_world(mc, player_obs(),
                                {"action": "clear_passage", "direction": "east"})
        self.assertTrue(result["ok"], result)
        self.assertFalse(any(path in ("/dig", "/place") for path, _ in mc.calls))

    def test_safe_floor_fill_not_blocked_by_home_protection(self):
        mc = in_home(TerrainMC(obstacle="air", gap=True))
        result = interact_world(mc, player_obs(),
                                {"action": "clear_passage", "direction": "east"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"]["placed_blocks"], 1)
        self.assertEqual(mc.name((1, 63, 0)), "cobblestone")

    def test_direct_natural_wall_dig_no_longer_blocked_by_home_memory(self):
        mc = in_home(TerrainMC(obstacle="dirt"))
        result = interact_world(mc, player_obs(),
                                {"action": "dig", "pos": [1, 64, 0]})
        self.assertTrue(result["ok"], result)
        self.assertIn("/dig", [path for path, _ in mc.calls])

    def test_physical_door_material_not_cleared_as_natural_dirt(self):
        mc = in_home(TerrainMC(obstacle="oak_door"), door=True)
        result = interact_world(mc, player_obs(),
                                {"action": "clear_passage", "direction": "east"})
        self.assertFalse(result["ok"], result)
        self.assertNotIn("/dig", [path for path, _ in mc.calls])
        self.assertIsNone(escape_protection_reason(mc, [1, 64, 0]))

    def test_direct_underfoot_dig_is_denied(self):
        mc = TerrainMC()
        mc.blocks[0, 62, 0] = "air"  # The current floor is the sole support.
        result = interact_world(mc, player_obs(),
                                {"action": "dig", "pos": [0, 63, 0]})
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["progress"]["protection_reason"],
                         "underfoot_support")
        self.assertNotIn("/dig", [path for path, _ in mc.calls])

    def test_night_refuge_target_requires_three_step_main_shaft(self):
        mc = TerrainMC()
        ensure_shaft(mc, [0, 65, 0], "overworld", surface_entry=True)
        self.assertIsNone(night_refuge_target(mc, [0, 65, 0]))
        self.assertTrue(note_stair(mc, [0, 65, 0], [1, 64, 0], (1, 0)))
        shallow = night_refuge_target(mc, [0, 65, 0])
        self.assertTrue(shallow["needs_extension"])
        self.assertEqual(shallow["pos"], [1, 64, 0])
        for x, y in ((2, 63), (3, 62), (4, 61)):
            self.assertTrue(note_stair(mc, [x-1, y+1, 0], [x, y, 0], (1, 0)))
        target = night_refuge_target(mc, [0, 65, 1], dimension="overworld")
        self.assertEqual(target["pos"], [3, 62, 0])
        self.assertFalse(target["needs_extension"])
        self.assertIsNone(night_refuge_target(mc, [40, 65, 0], max_distance=28))
        self.assertIsNone(night_refuge_target(mc, [0, 65, 1], dimension="nether"))

    def test_gravity_roof_still_blocks_home_exit(self):
        mc = in_home(TerrainMC(obstacle="dirt", roof="gravel"))
        result = interact_world(mc, player_obs(),
                                {"action": "clear_passage", "direction": "east"})
        self.assertFalse(result["ok"], result)
        self.assertNotIn("/dig", [path for path, _ in mc.calls])


class RecoverySchemaTests(unittest.TestCase):
    def test_emergency_shelter_preference_requires_boolean(self):
        valid, err = parse_skill_call({
            "reason": "旧矿道回程被水封住，先检查就地封闭避夜",
            "skill": "interact_world",
            "args": {"action": "setup_shelter", "prefer_emergency": True}})
        self.assertIsNone(err)
        self.assertTrue(valid["args"]["prefer_emergency"])
        _, err = parse_skill_call({
            "reason": "数据类型错误",
            "skill": "interact_world",
            "args": {"action": "setup_shelter", "prefer_emergency": "true"}})
        self.assertIn("布尔值", err)

    def test_documented_recover_corpse_is_valid(self):
        decision, error = parse_skill_call({
            "reason": "白天安全地拾回死亡掉落物",
            "skill": "interact_world",
            "args": {"action": "recover_corpse", "pos": [10.5, 69, 4.5]}})
        self.assertIsNone(error)
        self.assertEqual(decision["args"]["action"], "recover_corpse")

    def test_recover_corpse_rejects_invalid_position(self):
        _, error = parse_skill_call({
            "reason": "拾回装备", "skill": "interact_world",
            "args": {"action": "recover_corpse", "pos": [1, "NaN", 3]}})
        self.assertIsNotNone(error)


class MainShaftNightTests(unittest.TestCase):
    @staticmethod
    def main_shaft(mc):
        ensure_shaft(mc, [0, 64, 0], "overworld", surface_entry=True)
        for x, y in ((1, 63), (2, 62), (3, 61), (4, 60)):
            assert note_stair(mc, [x-1, y+1, 0], [x, y, 0], (1, 0))

    def test_setup_shelter_returns_nearby_shaft_target_without_digging(self):
        mc = TerrainMC()
        self.main_shaft(mc)
        with patch("agent_v4.shelter_emergency.emergency_space", return_value=None):
            result = setup_shelter(mc, player_obs(), {})
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["error"], "blocked_or_unreachable")
        self.assertEqual(result["progress"]["detail"], "return_main_shaft")
        self.assertEqual(result["progress"]["shaft_refuge_pos"], [3, 61, 0])
        self.assertNotIn("/dig", [path for path, _ in mc.calls])
        self.assertNotIn("/place", [path for path, _ in mc.calls])

    def test_shallow_main_shaft_requests_extension_not_a_new_burrow(self):
        mc = TerrainMC()
        ensure_shaft(mc, [0, 64, 0], "overworld", surface_entry=True)
        self.assertTrue(note_stair(mc, [0, 64, 0], [1, 63, 0], (1, 0)))
        with patch("agent_v4.shelter_emergency.emergency_space", return_value=None):
            result = setup_shelter(mc, player_obs(), {})
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["progress"]["detail"], "extend_main_shaft")
        self.assertTrue(result["progress"]["shaft_needs_extension"])
        self.assertNotIn("/dig", [path for path, _ in mc.calls])
        self.assertNotIn("/place", [path for path, _ in mc.calls])

    def test_explicit_emergency_preference_can_bypass_unreachable_shaft(self):
        mc = TerrainMC()
        self.main_shaft(mc)
        with (patch("agent_v4.shelter_emergency.emergency_space", return_value=None),
              patch("agent_v4.shelter_emergency._emergency_burrow",
                    return_value={"ok": True, "progress": {"shelter_sealed": True}}) as burrow):
            result = setup_shelter(mc, player_obs(), {"prefer_emergency": True})
        self.assertTrue(result["ok"], result)
        self.assertTrue(burrow.called)
        self.assertTrue(burrow.call_args.kwargs["player"])

    def test_verified_dry_main_shaft_is_reused_without_new_pocket(self):
        mc = TerrainMC()
        self.main_shaft(mc)
        mc.pos = [4.5, 60, .5]
        with (patch("agent_v4.shelter_emergency.emergency_space", return_value=None),
              patch("agent_v4.shelter_emergency._block", side_effect=lambda _ex, q:
                    "stone" if q[1] == 59 else "air")):
            result = setup_shelter(mc, {"player": {"pos": mc.pos[:],
                                          "dimension": "overworld"}}, {})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"]["shelter_type"], "existing_main_shaft")
        self.assertTrue(result["progress"]["shaft_stance_verified"])
        self.assertFalse(result["progress"]["shelter_sealed"])
        self.assertNotIn("/dig", [path for path, _ in mc.calls])
        self.assertNotIn("/place", [path for path, _ in mc.calls])

    def test_disabled_carve_action_never_builds(self):
        mc = TerrainMC()
        result = interact_world(mc, player_obs(),
                                {"action": "carve_shelter", "direction": "east"})
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["progress"]["detail"], "carve_shelter_disabled")
        self.assertNotIn("/dig", [path for path, _ in mc.calls])
        self.assertNotIn("/place", [path for path, _ in mc.calls])

    def test_repeated_setup_shelter_redirects_to_main_shaft_action(self):
        step = {"parsed_decision": {"skill": "interact_world",
                                    "args": {"action": "setup_shelter"}},
                "skill_result": {"ok": False, "progress": {
                    "detail": "return_main_shaft", "shaft_refuge_pos": [3, 61, 0]}}}
        warning = detect_stuck_warning([step, step])
        self.assertIn("explore_move", warning)
        self.assertIn("mine_down", warning)


class StatusStanceTests(unittest.TestCase):
    def test_authoritative_status_updates_underfoot_without_extra_reads(self):
        class Response:
            ok = True

            def json(self):
                return {"ok": True, "result": {"pos": [12.5, 71, -3.5]}}

        class Session:
            def __init__(self):
                self.requests = 0

            def request(self, *_args, **_kwargs):
                self.requests += 1
                return Response()

        mc = Minecraft.__new__(Minecraft)
        mc.session = Session()
        mc.base = "http://fake.invalid"
        mc.token = None
        mc.block_cache_ttl = 0
        mc._block_cache = {}
        mc.http_request_count = 0
        mc.http_endpoint_counts = {}
        result = mc.call("/status", method="GET")
        self.assertTrue(result["ok"])
        self.assertEqual(escape_protection_reason(mc, [12, 70, -4]),
                         "underfoot_support")
        self.assertEqual(mc.session.requests, 1)


if __name__ == "__main__":
    unittest.main()
