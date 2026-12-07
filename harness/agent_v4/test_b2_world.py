"""Track B2 API contract and failure-handling regression tests (no live game)."""
from __future__ import annotations

import unittest
import time

from agent_v4.reflex import ReflexController
from agent_v4.skills_world import (combat_engage, explore_move, interact_world,
                                   scan_surroundings, WORLD_SKILLS)
from agent_v4.schema import validate_reflex_event, validate_skill_result
try:
    from shared.core import ServiceError
except ImportError:
    from harness.shared.core import ServiceError


class FakeMinecraft:
    def __init__(self, answers=None, fail=None):
        self.calls = []
        self.answers = answers or {}
        self.fail = fail or {}

    def call(self, path, body=None, *, method="POST"):
        self.calls.append((path, body, method))
        if path in self.fail:
            raise self.fail[path]
        response = self.answers.get(path, {"ok": True, "result": {}})
        if callable(response):
            response = response(path, body)
        return response

    def paths(self):
        return [p for p, _, _ in self.calls]

    def body(self, path):
        return next(body for p, body, _ in self.calls if p == path)


def obs(*, health=20, food=20, oxygen=20, submerged=False,
        in_lava=False, on_fire=False, inventory=None, entities=None,
        armor=None, held=None, pos=None):
    return {
        "player": {"pos": pos or [10.5, 64, 10.5], "dimension": "overworld",
                   "health": health, "food": food, "oxygen": oxygen,
                   "submerged": submerged, "in_lava": in_lava,
                   "on_fire": on_fire, "held": held, "yaw": 0.0},
        "inventory": inventory or {},
        "nearby": {"entities": entities or [], "blocks": {}, "drops": []},
        "equipment": {"armor": armor or {}},
    }


def mob(name, eid, distance, pos=None, kind="hostile"):
    return {"id": eid, "name": name, "dist": distance,
            "pos": pos or [10.5, 64, 10.5 - distance], "type": kind}


class ReflexTests(unittest.TestCase):
    def setUp(self):
        self.reflex = ReflexController(refresh=False)

    def assert_events_valid(self, events):
        self.assertTrue(events)
        for event in events:
            self.assertIsNone(validate_reflex_event(event))

    def test_drowning_preemptively_uses_persistent_posture(self):
        mc = FakeMinecraft()
        after, events = self.reflex.tick(mc, obs(submerged=True, oxygen=10))
        self.assertEqual(mc.paths(), ["/posture", "/get_block", "/find_blocks"])
        self.assertTrue(mc.body("/posture")["jump"])
        self.assertEqual(events[0]["kind"], "drowning_rescue")
        self.assert_events_valid(events)
        self.assertEqual(after["player"]["oxygen"], 10)

    def test_underwater_roof_and_dry_shore_escape(self):
        mc = FakeMinecraft(answers={
            "/get_block": lambda _, body: {"ok": True, "result": {
                "name": "dirt" if body["pos"] == [10, 66, 10] else "air"}},
            "/find_blocks": {"ok": True, "result": {"blocks": [
                {"name": "grass_block", "pos": [14, 63, 12]}]}}})
        _, events = self.reflex.tick(mc, obs(submerged=True, oxygen=300))
        self.assertIn("/control", mc.paths())
        self.assertEqual(mc.body("/control")["ms"], 1200)
        self.assertIn("/move_to", mc.paths())
        self.assertEqual(mc.body("/move_to")["timeout"], 6000)
        self.assertTrue(any(e["kind"] == "drowning_shore_escape" for e in events))

    def test_fire_prefers_water_bucket_support_block(self):
        mc = FakeMinecraft(answers={
            "/interact": {"ok": True, "result": {"changed": True}}
        })
        _, events = self.reflex.tick(mc, obs(on_fire=True, inventory={"water_bucket": 1}))
        self.assertEqual(mc.paths(), ["/interact"])
        self.assertEqual(mc.body("/interact"), {"pos": [10, 63, 10],
                                                "item": "water_bucket"})
        self.assertEqual(events[0]["kind"], "fire_water")

    def test_failed_water_placement_falls_back_to_retreat(self):
        mc = FakeMinecraft(answers={
            "/interact": {"ok": True, "result": {"changed": False}}
        })
        _, events = self.reflex.tick(mc, obs(on_fire=True, inventory={"water_bucket": 1}))
        self.assertEqual(mc.paths(), ["/interact", "/move_to"])
        self.assertEqual(events[0]["error"], "water_not_placed")
        self.assertTrue(any(e["kind"] == "fire_retreat" for e in events))

    def test_lava_without_water_retreats(self):
        mc = FakeMinecraft()
        _, events = self.reflex.tick(mc, obs(in_lava=True))
        self.assertIn("/move_to", mc.paths())
        req = mc.body("/move_to")
        self.assertTrue(req["allow_partial"])
        self.assertEqual(req["timeout"], 6000)
        self.assertEqual(events[0]["kind"], "fire_retreat")

    def test_netherit_lava_does_not_place_water(self):
        mc = FakeMinecraft()
        state = obs(in_lava=True, inventory={"water_bucket": 1})
        state["player"]["dimension"] = "minecraft:the_nether"
        self.reflex.tick(mc, state)
        self.assertNotIn("/interact", mc.paths())
        self.assertIn("/move_to", mc.paths())

    def test_auto_eat_equip_then_use(self):
        mc = FakeMinecraft()
        _, events = self.reflex.tick(mc, obs(food=13, inventory={"bread": 3}))
        self.assertEqual(mc.paths(), ["/equip", "/use_item"])
        self.assertEqual(mc.body("/equip"), {"item": "bread", "slot": "hand"})
        self.assertEqual(mc.body("/use_item"), {"item": "bread"})
        self.assertEqual([e["kind"] for e in events], ["equip_food", "auto_eat"])

    def test_auto_eat_on_injured_and_low_saturation(self):
        mc = FakeMinecraft()
        self.reflex.tick(mc, obs(health=12, food=19, inventory={"cooked_beef": 1}))
        self.assertIn("/use_item", mc.paths())

    def test_injured_eats_safe_raw_meat_when_no_cooked_food(self):
        for item in ("beef", "porkchop", "mutton", "rabbit", "salmon", "cod"):
            with self.subTest(item=item):
                mc = FakeMinecraft()
                _, events = self.reflex.tick(mc, obs(health=9, food=17,
                                                     inventory={item: 3}))
                self.assertEqual(mc.paths(), ["/equip", "/use_item"])
                self.assertEqual(mc.body("/use_item"), {"item": item})
                self.assertEqual([e["kind"] for e in events],
                                 ["equip_food", "auto_eat"])

    def test_eating_prefers_cooked_and_avoids_poison_risk(self):
        mc = FakeMinecraft()
        self.reflex.tick(mc, obs(health=9, food=17,
                                inventory={"beef": 4, "cooked_beef": 1}))
        self.assertEqual(mc.body("/use_item"), {"item": "cooked_beef"})
        for health, food, items in ((20, 17, {"beef": 3}),
                                     (9, 17, {"chicken": 3}),
                                     (9, 20, {"beef": 3})):
            with self.subTest(health=health, food=food, items=items):
                mc = FakeMinecraft()
                self.reflex.tick(mc, obs(health=health, food=food,
                                        inventory=items))
                self.assertNotIn("/use_item", mc.paths())

    def test_auto_equip_upgrade_torso(self):
        mc = FakeMinecraft()
        old = {"chest": {"name": "leather_chestplate"}}
        _, events = self.reflex.tick(mc, obs(inventory={"iron_chestplate": 1},
                                             armor=old))
        self.assertEqual(mc.body("/equip"), {"item": "iron_chestplate", "slot": "torso"})
        self.assertEqual(events[0]["kind"], "equip_armor")

    def test_do_not_downgrade_armor(self):
        mc = FakeMinecraft()
        self.reflex.tick(mc, obs(inventory={"golden_chestplate": 1},
                                 armor={"chest": {"name": "diamond_chestplate"}}))
        self.assertNotIn("/equip", mc.paths())

    def test_skeleton_and_spider_not_zombie_only(self):
        for kind in ("skeleton", "spider"):
            with self.subTest(kind=kind):
                mc = FakeMinecraft()
                _, events = self.reflex.tick(
                    mc, obs(inventory={"iron_sword": 1}, entities=[mob(kind, 42, 3)]))
                self.assertEqual(mc.body("/attack"),
                                 {"entity_id": 42, "max_hits": 2, "interval_ms": 625})
                self.assertIn("hostile_attack", [x["kind"] for x in events])

    def test_close_creeper_retreats_not_attacks(self):
        mc = FakeMinecraft()
        self.reflex.tick(mc, obs(entities=[mob("creeper", 44, 3)]))
        self.assertIn("/move_to", mc.paths())
        self.assertNotIn("/attack", mc.paths())

    def test_unarmored_pickaxe_only_does_not_attack_zombie(self):
        mc = FakeMinecraft()
        self.reflex.tick(mc, obs(health=18, inventory={"wooden_pickaxe": 1},
                                 entities=[mob("zombie", 44, 3)]))
        self.assertIn("/move_to", mc.paths())
        self.assertNotIn("/attack", mc.paths())

    def test_low_health_and_three_hostiles_retreat(self):
        for health, mobs in ((8, [mob("skeleton", 2, 4)]),
                             (20, [mob("spider", i, 4) for i in range(3)])):
            with self.subTest(health=health, count=len(mobs)):
                mc = FakeMinecraft(answers={
                    "/get_block": {"ok": True, "result": {"name": "air"}}})
                self.reflex.tick(mc, obs(health=health, entities=mobs))
                self.assertIn("/move_to", mc.paths())
                self.assertNotIn("/attack", mc.paths())

    def test_service_error_nonfatal_and_reported(self):
        mc = FakeMinecraft(fail={"/attack": ServiceError("busy")})
        after, events = self.reflex.tick(mc, obs(inventory={"iron_sword": 1},
                                                 entities=[mob("spider", 12, 2)]))
        self.assertEqual(after["player"]["health"], 20)
        self.assertEqual(events[-1]["error"], "busy")
        self.assertFalse(events[-1]["ok"])
        self.assert_events_valid(events)

    def test_reobserve_status_inventory_without_blind_retry(self):
        mc = FakeMinecraft(answers={
            "/status": {"ok": True, "result": {"health": 18, "food": 20}},
            "/inventory": {"ok": True, "result": {"items": [
                {"name": "bread", "count": 1}], "armor": {}}},
        })
        after, events = ReflexController().tick(mc, obs(food=13, inventory={"bread": 2}))
        self.assertEqual(mc.paths(), ["/equip", "/use_item", "/status", "/inventory"])
        self.assertEqual(after["player"]["food"], 20)
        self.assertEqual(after["inventory"], {"bread": 1})
        self.assertTrue(all(e.get("ok") for e in events))


class WorldSkillsTests(unittest.TestCase):
    def test_continuity_surface_checks_local_floor_before_horizontal_travel(self):
        mc = FakeMinecraft(answers={
            "/get_block": {"ok": True, "result": {"name": "air"}},
            "/move_to": {"ok": True, "result": {"pos": [26.5, 49, 10.5]}},
        })
        state = obs()
        state["player"]["terrain"] = {"state": "surface", "source": "continuity",
                                      "confidence": "low"}
        result = explore_move(mc, state, {"direction": "east", "distance": 16})
        self.assertFalse(result["ok"])
        self.assertEqual(result["progress"]["navigation_status"], "blocked")
        self.assertNotIn("/move_to", mc.paths())

    def test_confirmed_underground_keeps_official_pathfinder_authority(self):
        mc = FakeMinecraft(answers={
            "/get_block": {"ok": True, "result": {"name": "air"}},
            "/move_to": {"ok": True, "result": {"pos": [26.5, 49, 10.5]}},
            "/status": {"ok": True, "result": {"pos": [26.5, 49, 10.5],
                                                "ready": True, "dimension": "overworld"}},
        })
        state = obs()
        state["player"]["terrain"] = {"state": "underground", "confidence": "medium"}
        explore_move(mc, state, {"direction": "east", "distance": 16})
        self.assertIn("/move_to", mc.paths())

    def test_surface_walk_reobserves_after_small_descent_without_flat_penalty(self):
        class SlopeWorld(FakeMinecraft):
            def __init__(self, slope):
                super().__init__()
                self.pos = [10.5, 64, 10.5]
                self.slope = slope

            def call(self, path, body=None, *, method="POST"):
                self.calls.append((path, body, method))
                if path == "/get_block":
                    x, y, _ = body["pos"]
                    ground = 63 - max(0, x - 10) if self.slope else 63
                    return {"ok": True, "result": {"name": "stone" if y <= ground else "air"}}
                if path == "/move_to":
                    # No Y constraint permits A* to take a downhill detour.
                    y = body.get("y", self.pos[1] - (4 if self.slope else 0))
                    self.pos = [body["x"], y, body["z"]]
                    return {"ok": True, "result": {"pos": list(self.pos)}}
                if path == "/status":
                    return {"ok": True, "result": {"pos": list(self.pos), "ready": True,
                                                   "dimension": "overworld", "in_water": False,
                                                   "submerged": False}}
                return {"ok": True, "result": {}}

        state = obs()
        state["player"]["terrain"] = {"state": "surface", "confidence": "medium"}
        downhill = SlopeWorld(slope=True)
        result = explore_move(downhill, state, {"direction": "east", "distance": 16})
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["progress"]["reached"])
        self.assertEqual(result["progress"]["movement_error"], "vertical_descent_reobserve")
        self.assertEqual(result["progress"]["to"][1], 62)
        self.assertEqual(downhill.paths().count("/move_to"), 1)

        flat = SlopeWorld(slope=False)
        result = explore_move(flat, state, {"direction": "east", "distance": 16})
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["progress"]["reached"])
        self.assertEqual(result["progress"]["to"][1], 64)
        self.assertGreaterEqual(flat.paths().count("/move_to"), 2)

        # A locally uncertain terrain label must not bypass the short dry
        # check when the last real surface observation is still adjacent.
        uncertain = obs()
        uncertain["player"]["terrain"] = {"state": "unknown", "confidence": "low",
                                         "last_surface_pos": [10.5, 65, 10.5]}
        nearby = SlopeWorld(slope=True)
        result = explore_move(nearby, uncertain, {"direction": "east", "steps": 16})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"]["movement_error"], "vertical_descent_reobserve")
        self.assertEqual(result["progress"]["to"][1], 62)
        self.assertEqual(nearby.paths().count("/move_to"), 1)

        # A shallow roof can label the same adjoining surface shaft as
        # underground; the local 3-D anchor is still more specific evidence.
        uncertain["player"]["terrain"]["state"] = "underground"
        under_roof = SlopeWorld(slope=True)
        result = explore_move(under_roof, uncertain, {"direction": "east", "steps": 16})
        self.assertEqual(result["progress"]["movement_error"], "vertical_descent_reobserve")
        self.assertEqual(result["progress"]["to"][1], 62)
        self.assertEqual(under_roof.paths().count("/move_to"), 1)

        # An old distant surface position must not restrict underground-style
        # A* navigation or add local /get_block round trips.
        uncertain["player"]["terrain"]["last_surface_pos"] = [90.5, 95, 90.5]
        far = SlopeWorld(slope=True)
        result = explore_move(far, uncertain, {"direction": "east", "steps": 16})
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["progress"]["reached"], result)
        self.assertEqual(result["progress"]["movement_error"], "vertical_descent_reobserve")
        self.assertEqual(result["progress"]["to"][1], 60)
        self.assertNotIn("/get_block", far.paths())

        explicit = SlopeWorld(slope=True)
        result = explore_move(explicit, uncertain, {"x": 26.5, "y": 62, "z": 10.5})
        self.assertTrue(result["progress"]["reached"], result)
        self.assertNotIn("/get_block", explicit.paths())

    def test_explicit_height_near_target_requires_actual_vertical_arrival(self):
        # Official step 78: a 1-block height error plus 1-block horizontal
        # offset must not be silently accepted with zero /move_to calls.
        for requested_y in (63, 65):
            with self.subTest(requested_y=requested_y):
                endpoint = [11.5, requested_y, 10.5]
                mc = FakeMinecraft(answers={
                    "/move_to": {"ok": True, "result": {"pos": endpoint}},
                    "/status": {"ok": True, "result": {
                        "pos": endpoint, "dimension": "overworld", "ready": True}},
                })
                result = explore_move(mc, obs(), {"x": 11.5, "y": requested_y,
                                                   "z": 10.5})
                self.assertTrue(result["progress"]["reached"], result)
                self.assertEqual(result["progress"]["to"], endpoint)
                self.assertEqual(mc.paths().count("/move_to"), 1)
                self.assertEqual(mc.body("/move_to")["range"], 0)

        stationary = [10.5, 64, 10.5]
        stuck = FakeMinecraft(answers={
            "/move_to": {"ok": True, "result": {"pos": stationary, "partial": True}},
            "/status": {"ok": True, "result": {"pos": stationary,
                                                "dimension": "overworld", "ready": True}},
        })
        failed = explore_move(stuck, obs(), {"x": 11.5, "y": 65, "z": 10.5})
        self.assertFalse(failed["progress"]["reached"], failed)
        self.assertGreaterEqual(stuck.paths().count("/move_to"), 1)

        # V5.1: even fractional Y / Y-less one-block destinations require
        # an actual displacement. The old GoalNear(1.5) shortcut reported
        # success with zero calls at official step_idx=3.
        for near_goal in ({"x": 11.5, "y": 64.4, "z": 10.5},
                          {"x": 11.5, "z": 10.5}):
            mc = FakeMinecraft()
            result = explore_move(mc, obs(), near_goal)
            self.assertFalse(result["progress"]["reached"], result)
            self.assertFalse(result["ok"], result)
            self.assertGreaterEqual(mc.paths().count("/move_to"), 1)

    def assert_result_valid(self, result):
        self.assertIsNone(validate_skill_result(result), result)
        self.assertEqual(set(result), {"ok", "skill", "progress", "error",
                                        "api_calls", "elapsed_s"})

    def test_all_four_registered(self):
        self.assertEqual(set(WORLD_SKILLS), {"explore_move", "combat_engage",
                                             "interact_world", "scan_surroundings"})

    def test_partial_success_requires_three_blocks_movement(self):
        mc = FakeMinecraft(answers={
            "/move_to": {"ok": True, "result": {
                "pos": [10.5, 64, 16.5], "partial": True, "dist": 19}}
        })
        result = explore_move(mc, obs(), {"direction": "south", "distance": 24})
        self.assertTrue(result["ok"])
        self.assertEqual(result["progress"]["moved"], 6)
        self.assertEqual(result["progress"]["remaining_distance"], 18)
        self.assertEqual(result["progress"]["navigation_status"], "progress")
        self.assertFalse(result["progress"]["reached"])
        self.assertLessEqual(mc.body("/move_to")["timeout"], 10000)
        self.assert_result_valid(result)

    def test_partial_short_movement_fails_without_crash(self):
        mc = FakeMinecraft(answers={
            "/move_to": {"ok": True, "result": {
                "pos": [10.5, 64, 12], "partial": True}}
        })
        result = explore_move(mc, obs(), {"x": 150, "z": 90})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "action_unverified")
        self.assert_result_valid(result)

    def test_bad_direction_no_api(self):
        mc = FakeMinecraft()
        result = explore_move(mc, obs(), {"direction": "diagonal"})
        self.assertEqual(result["api_calls"], 0)
        self.assert_result_valid(result)

    def test_explore_up_climbs_a_two_block_pit(self):
        mc = FakeMinecraft(answers={
            "/move_to": {"ok": True, "result": {"pos": [10.5, 66, 10.5]}}
        })
        result = explore_move(mc, obs(), {"direction": "up"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(mc.body("/move_to")["y"], 66)
        self.assertGreaterEqual(result["progress"]["climbed"], 1)

    def test_combat_skeleton_spider_and_hunt_cow(self):
        for name, kind in (("skeleton", "hostile"), ("spider", "hostile"),
                           ("cow", "animal")):
            with self.subTest(name=name):
                mc = FakeMinecraft(answers={
                    "/attack": {"ok": True, "result": {"hits": 2, "killed": False}}
                })
                result = combat_engage(mc, obs(
                    inventory={"stone_sword": 1},
                    entities=[mob(name, 9, 4, kind=kind)]),
                    {"target_type": name})
                self.assertFalse(result["ok"])
                self.assertFalse(result["progress"]["killed"])
                self.assertEqual(result["progress"]["status"], "partial")
                self.assertEqual(mc.body("/attack")["entity_id"], 9)
                self.assert_result_valid(result)

    def test_combat_ranged_uses_shoot(self):
        mc = FakeMinecraft(answers={
            "/shoot": {"ok": True, "result": {"fired": True}}
        })
        result = combat_engage(mc, obs(inventory={"bow": 1, "arrow": 8},
                                       entities=[mob("skeleton", 8, 13)]),
                               {"entity_id": 8})
        self.assertTrue(result["ok"])
        self.assertIn("/shoot", mc.paths())
        self.assertEqual(mc.body("/shoot")["weapon"], "bow")
        self.assert_result_valid(result)

    def test_combat_zombie_only_completes_after_confirmed_kill(self):
        replies = iter([{"hits": 3, "killed": False},
                        {"hits": 1, "killed": True}])
        mc = FakeMinecraft(answers={
            "/attack": lambda *_: {"ok": True, "result": next(replies)},
            "/status": {"ok": True, "result": {"health": 18, "alive": True}},
        })
        result = combat_engage(mc, obs(inventory={"iron_sword": 1},
                                       entities=[mob("zombie", 41, 2)]),
                               {"mode": "attack", "entity_id": 41})
        self.assertTrue(result["ok"], result)
        self.assertEqual(mc.paths().count("/attack"), 2)
        self.assertEqual(result["progress"]["hits_attempted"], 4)
        self.assertEqual(result["progress"]["attack_rounds"], 2)
        self.assertEqual(result["progress"]["status"], "completed")

    def test_combat_attempts_without_kill_are_partial(self):
        mc = FakeMinecraft(answers={
            "/attack": {"ok": True, "result": {"hits": 3, "killed": False}},
            "/status": {"ok": True, "result": {"health": 18}},
        })
        result = combat_engage(mc, obs(inventory={"iron_sword": 1},
                                       entities=[mob("zombie", 42, 2)]),
                               {"entity_id": 42})
        self.assertFalse(result["ok"])
        self.assertEqual(mc.paths().count("/attack"), 3)
        self.assertEqual(result["progress"]["hits_attempted"], 9)
        self.assertEqual(result["progress"]["status"], "partial")
        self.assertEqual(result["progress"]["detail"], "target_alive")

    def test_combat_low_health_stops_before_followup(self):
        mc = FakeMinecraft(answers={
            "/attack": {"ok": True, "result": {"hits": 3, "killed": False}},
            "/status": {"ok": True, "result": {"health": 4}},
        })
        result = combat_engage(mc, obs(inventory={"iron_sword": 1},
                                       entities=[mob("zombie", 43, 2)]),
                               {"entity_id": 43})
        self.assertFalse(result["ok"])
        self.assertEqual(mc.paths().count("/attack"), 1)
        self.assertEqual(result["progress"]["stop_reason"], "unsafe_to_continue")

    def test_combat_flee_without_hitting(self):
        mc = FakeMinecraft(answers={
            "/move_to": {"ok": True, "result": {"pos": [10.5, 64, 20.5]}}
        })
        result = combat_engage(mc, obs(entities=[mob("creeper", 7, 3)]),
                               {"target_type": "creeper", "mode": "flee"})
        self.assertTrue(result["ok"])
        self.assertNotIn("/attack", mc.paths())
        self.assert_result_valid(result)

    def test_low_hp_hunt_obeys_explicit_attack_without_switching_to_flee(self):
        mc = FakeMinecraft(answers={
            "/attack": {"ok": True, "result": {"hits": 1, "killed": True}}
        })
        state = obs(health=3.33, inventory={"wooden_sword": 1},
                    entities=[mob("chicken", 353, 3, kind="animal")])
        result = combat_engage(mc, state, {"mode": "attack", "entity_id": 353})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"]["mode"], "attack")
        self.assertIn("/attack", mc.paths())
        self.assertNotIn("/move_to", mc.paths())

    def test_distant_attack_reports_verified_chase_even_if_no_hits(self):
        # Official step 41 chased a sheep about 30 horizontal meters, got no
        # hits and omitted the displacement from the failure feedback.
        state=obs(inventory={"stone_axe":1},entities=[
            mob("sheep",94,23.5,pos=[-10.5,64,23.5],kind="animal")])
        remote=[-14.5,70,23.5]
        mc=FakeMinecraft(answers={
            "/attack":{"ok":True,"result":{"hits":0,"killed":False}},
            "/status":{"ok":True,"result":{"pos":remote}},
        })
        result=combat_engage(mc,state,{"mode":"attack","entity_id":94})
        self.assertFalse(result["ok"],result)
        self.assertEqual(result["progress"]["detail"],"attack_unverified")
        self.assertEqual(result["progress"]["from"],[10.5,64,10.5])
        self.assertEqual(result["progress"]["to"],remote)
        self.assertGreater(result["progress"]["moved"],25)
        self.assertEqual(result["progress"]["vertical_change"],6)
        self.assertEqual(mc.paths().count("/status"),1)

        # An API-level attack error can also happen *after* its chase moved.
        uncertain=FakeMinecraft(answers={
            "/status":{"ok":True,"result":{"pos":remote}}},
            fail={"/attack":ServiceError("path_not_found")})
        failed=combat_engage(uncertain,state,{"mode":"attack","entity_id":94})
        self.assertFalse(failed["ok"])
        self.assertEqual(failed["progress"]["to"],remote)

        unobserved=FakeMinecraft(answers={
            "/attack":{"ok":True,"result":{"hits":0,"killed":False}}},
            fail={"/status":ServiceError("busy")})
        unknown=combat_engage(unobserved,state,{"entity_id":94})
        self.assertTrue(unknown["progress"]["position_unverified"])
        self.assertNotIn("to",unknown["progress"])

        nearby=FakeMinecraft(answers={
            "/attack":{"ok":True,"result":{"hits":1,"killed":False}}})
        close=obs(entities=[mob("sheep",95,3,kind="animal")])
        self.assertFalse(combat_engage(nearby,close,{"entity_id":95})["ok"])
        self.assertEqual(nearby.paths().count("/status"),1)

    def test_failed_reflex_retreat_never_blocks_model_self_defense(self):
        from agent_v4.skills_resource import _reflex, gather_block
        stuck = [{"kind": "hostile_retreat", "ok": False, "error": "path_not_found"},
                 {"kind": "retreat_short_no_clear_target", "ok": False}]
        escaped = [{"kind": "hostile_retreat", "ok": True, "action": "/move_to"}]
        self.assertTrue(_reflex(lambda: stuck))  # Abort lengthy harvesting.
        self.assertTrue(_reflex(lambda: escaped))
        self.assertFalse(_reflex(lambda: [{"kind": "equip_weapon", "ok": True}]))

        # A failed retreat is still enough to abort a prolonged harvest before
        # further scouting/digging; leave the tactical choice to the model.
        gather_mc = FakeMinecraft()
        harvested = gather_block(gather_mc, obs(),
                                 {"block_types": ["birch_log"], "count": 3, "radius": 4},
                                 reflex_cb=lambda: stuck)
        self.assertEqual(harvested["error"], "interrupted_by_danger")
        self.assertNotIn("/get_blocks", gather_mc.paths())

        state = obs(health=6.5, inventory={"wooden_sword": 1},
                    entities=[mob("skeleton", 412, 2)])
        attack = {"mode": "attack", "entity_id": 412}
        mc = FakeMinecraft(answers={
            "/attack": {"ok": True, "result": {"hits": 1, "killed": False}},
        })
        result = combat_engage(mc, state, attack, reflex_cb=lambda: stuck)
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["progress"]["status"], "partial")
        self.assertIn("/attack", mc.paths())

        blocked = FakeMinecraft()
        fire_escaped = [{"kind": "fire_retreat", "ok": True}]
        result = combat_engage(blocked, state, attack, reflex_cb=lambda: fire_escaped)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "interrupted_by_danger")
        self.assertNotIn("/attack", blocked.paths())

    def test_combat_does_not_hit_players(self):
        mc = FakeMinecraft()
        result = combat_engage(mc, obs(entities=[
            mob("player", 5, 2, kind="player")]), {"entity_id": 5})
        self.assertFalse(result["ok"])
        self.assertNotIn("/attack", mc.paths())
        self.assert_result_valid(result)

    def test_disappeared_entity_gets_sixty_second_cooldown(self):
        mc = FakeMinecraft()
        state = obs(entities=[])
        first = combat_engage(mc, state, {"entity_id": 88})
        self.assertEqual(first["error"], "blocked_or_unreachable")
        deadline = mc.unreachable_entities[88]
        self.assertLessEqual(deadline, time.monotonic() + 61)
        self.assertGreater(deadline, time.monotonic() + 58)
        second = combat_engage(mc, state, {"entity_id": 88})
        self.assertEqual(second["error"], "blocked_or_unreachable")
        self.assertNotIn("/attack", mc.paths())

    def test_reflex_callback_exception_normalized_for_combat_and_interaction(self):
        def failed_reflex():
            raise RuntimeError("reflex_disconnected")
        for skill, state, args in (
            (combat_engage, obs(entities=[mob("zombie", 9, 3)]), {"entity_id": 9}),
            (interact_world, obs(), {"action": "use_item", "item": "bread"}),
        ):
            with self.subTest(skill=skill.__name__):
                mc = FakeMinecraft()
                result = skill(mc, state, args, reflex_cb=failed_reflex)
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"], "interrupted_by_danger")
                self.assertNotIn("_Interrupted", result["error"])
                self.assert_result_valid(result)

    def test_place_use_block_water_bucket_use_item_and_sleep(self):
        for action, response, endpoint in (
            ("place", {"placed": "torch", "pos": [10, 64, 11]}, "/place"),
            ("use_block", {"changed": True}, "/interact"),
            ("use_item", {"used": {"bread": 1}}, "/use_item"),
            ("sleep", {"slept": True}, "/interact")):
            with self.subTest(action=action):
                mc = FakeMinecraft(answers={endpoint: {"ok": True, "result": response}})
                result = interact_world(mc, obs(), {"action": action,
                    "item": "torch" if action == "place" else
                            "bread" if action == "use_item" else
                            "water_bucket" if action == "use_block" else None,
                    "pos": [10, 64, 11]})
                self.assertTrue(result["ok"], result)
                self.assertIn(endpoint, mc.paths())
                self.assert_result_valid(result)
                if action == "use_block":
                    self.assertEqual(mc.body("/interact")["item"], "water_bucket")

    def test_loot_chest_uses_window_view_and_act_container(self):
        mc = FakeMinecraft(answers={
            "/window/view": {"ok": True, "result": {
                "sections": {"container": [
                    {"name": "diamond", "count": 3},
                    {"name": "rotten_flesh", "count": 2},
                    {"name": "poisonous_potato", "count": 4} ]}}},
            "/window/act": {"ok": True, "result": {
                "done": [{"op": "take", "from": "container",
                          "took": {"diamond": 3}}]}}
        })
        result = interact_world(mc, obs(), {"action": "loot_chest", "pos": [3, 64, 9]})
        self.assertTrue(result["ok"])
        self.assertEqual(mc.paths(), ["/window/view", "/window/act"])
        body = mc.body("/window/act")
        self.assertEqual(body["target"], {"pos": [3, 64, 9]})
        self.assertEqual(body["ops"][0], {
            "op": "take", "from": "container", "item": "diamond", "count": 3})
        self.assertFalse(any(op["item"] == "poisonous_potato" for op in body["ops"]))
        self.assertEqual(result["progress"]["looted"], {"diamond": 3})
        self.assert_result_valid(result)

    def test_scan_finds_requested_types(self):
        mc = FakeMinecraft(answers={
            "/find_blocks": {"ok": True, "result": {"total": 2, "blocks": [
                {"name": "iron_ore", "pos": [6, 43, 3]},
                {"name": "oak_log", "pos": [9, 65, 5]}]}}
        })
        result = scan_surroundings(mc, obs(), {
            "block_types": ["iron_ore", "oak_log"], "radius": 48})
        self.assertTrue(result["ok"])
        self.assertEqual(result["progress"]["found"]["iron_ore"], [[6, 43, 3]])
        self.assertEqual(mc.body("/find_blocks")["types"], ["iron_ore", "oak_log"])
        self.assertEqual(result["api_calls"], 1)
        self.assert_result_valid(result)

    def test_reflex_callback_preempts_nonfatal(self):
        mc = FakeMinecraft()
        result = explore_move(mc, obs(), {"direction": "north"},
                              reflex_cb=lambda: [{"kind": "fire_retreat", "ok": True}])
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "interrupted_by_danger")
        self.assertEqual(mc.paths(), [])
        self.assert_result_valid(result)

    def test_reflex_counterattack_is_advisory_but_retreat_still_interrupts(self):
        from agent_v4.skills_world import _Execution, _Interrupted

        # setup_shelter uses the default execution wrapper for its placement calls.
        mc = FakeMinecraft(answers={"/place": {"ok": True, "result": {"placed": "stone"}}})
        ex = _Execution(mc, "interact_world", lambda: [{"kind": "hostile_attack", "ok": True}])
        self.assertEqual(ex.call("/place", {"item": "stone", "pos": [10, 64, 11]}),
                         {"placed": "stone"})
        self.assertEqual(mc.paths(), ["/place"])
        self.assertEqual([e["kind"] for e in ex.alerts], ["hostile_attack", "hostile_attack"])

        urgent = FakeMinecraft()
        ex = _Execution(urgent, "interact_world", lambda: [{"kind": "hostile_retreat", "ok": True}])
        with self.assertRaises(_Interrupted):
            ex.call("/place", {"item": "stone", "pos": [10, 64, 11]})
        self.assertEqual(urgent.paths(), [])

    def test_service_error_preserves_structured_return(self):
        mc = FakeMinecraft(fail={"/find_blocks": ServiceError("timeout_unknown_outcome")})
        result = scan_surroundings(mc, obs(), {"block_types": ["diamond_ore"]})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "timeout")
        self.assertEqual(result["api_calls"], 1)
        self.assert_result_valid(result)


if __name__ == "__main__":
    unittest.main()
