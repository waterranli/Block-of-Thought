"""Unit tests for V5 LLM-first policy, spatial perception, and safe atomic primitives."""
from __future__ import annotations

import json
import unittest
from unittest.mock import Mock, patch

from agent_v4.decision_cycle import choose_next_decision
from agent_v4.obs_builder import build_compact_state
from agent_v4.policy_v5 import V5TeacherPolicy
from agent_v4.skills_world import interact_world
from agent_v4.spatial_view import build_spatial_view


class TestV5LlmFirst(unittest.TestCase):
    def test_spatial_view_detects_pit_roof_and_cardinals(self):
        blocks = {
            (10, 61, 10): "stone",  # underfoot
            (10, 64, 10): "stone",  # overhead dy=2
            (10, 62, 9): "stone",   # north wall
            (10, 63, 9): "stone",
            (11, 62, 10): "stone",  # east wall
            (11, 63, 10): "stone",
            (9, 62, 10): "stone",   # west wall
            (9, 63, 10): "stone",
            (10, 62, 11): "air",    # south open
            (10, 63, 11): "air",
            (10, 61, 11): "stone",
        }
        mc = Mock()
        mc.call.side_effect = lambda ep, body=None, method="POST": {
            "ok": True, "result": {"name": blocks.get(tuple(body["pos"]), "air")}
        } if ep == "/get_block" else {"ok": True, "result": {}}
        raw = {
            "player": {"pos": [10.5, 62.0, 10.5]},
            "nearby": {"blocks": {"birch_log": [[12.0, 72.0, 10.0]]},
                       "entities": [{"id": 7, "name": "spider", "type": "hostile",
                                     "pos": [18.0, 52.0, 10.0], "dist": 12.5}]},
        }
        sp = build_spatial_view(
            mc, raw, [10.5, 62.0, 10.5], {"birch_log": [[12.0, 72.0, 10.0]]},
            [{"id": 7, "name": "spider", "type": "hostile", "dist": 12.5, "exposed": False}],
            probe=True,
        )
        self.assertTrue(sp["vertical"]["in_pit"])
        self.assertIn("solid_roof(stone, pos=[10, 64, 10])", sp["vertical"]["overhead"])
        self.assertIn("wall_blocked(at [10, 62, 9]: stone)", sp["cardinal"]["north"])
        self.assertIn("open_flat", sp["cardinal"]["south"])
        self.assertIn("above+10", sp["resources_rel"]["birch_log"])
        self.assertIn("dy=-10", sp["entities_rel"][0])

    def test_step_down_requires_verified_second_layer_support(self):
        # Official step 87: four supposed step-down exits had air below the
        # candidate foothold; the dry-route executor correctly rejected them.
        blocks = {(0, 64, 0): "grass_block", (0, 63, -1): "stone",
                  (1, 63, 0): "water"}
        mc = Mock()
        mc.call.side_effect = lambda path, body=None, method="POST": {
            "ok": True, "result": {"name": blocks.get(tuple(body["pos"]), "air")}
        }
        view = build_spatial_view(mc, {}, [.5, 65, .5], {}, [], probe=True)
        self.assertEqual(view["cardinal"]["north"], "step_down(-1 at 1m)")
        self.assertEqual(view["cardinal"]["south"], "drop_cliff(at 1m)")
        self.assertEqual(view["cardinal"]["east"], "drop_unsafe(at 1m)")
        self.assertEqual(view["cardinal"]["west"], "drop_cliff(at 1m)")
        self.assertLessEqual(mc.call.call_count, 20)

    def test_unknown_drop_support_is_not_invented_without_probes(self):
        mc = Mock()
        known = [{"name": "air", "pos": [0, h, -1]} for h in (64, 65, 66)]
        view = build_spatial_view(mc, {"visible_blocks": known}, [.5, 65, .5],
                                  {}, [], probe=False)
        self.assertEqual(view["cardinal"]["north"], "drop_unknown(at 1m)")
        mc.call.assert_not_called()

    def test_v5_policy_memory_history_and_dynamic_thinking(self):
        calls = []
        class FakeTeacher:
            def ask(self, model, system, state, *, max_tokens=500, thinking=False, messages=None):
                calls.append({"max_tokens": max_tokens, "thinking": thinking, "messages": messages})
                return {
                    "thought": "先砍树建立基础木器",
                    "plan": ["砍4根木头", "做工作台和木镐"],
                    "memory": ["出生点附近有白桦林"],
                    "skill": "gather_block",
                    "args": {"block_types": ["birch_log"], "count": 4},
                }, {"total_tokens": 100}

        policy = V5TeacherPolicy(teacher=FakeTeacher(), max_tokens=768, history_turns=3)
        st0 = {"step": 0, "player": {"pos": [0, 64, 0], "dimension": "overworld"},
               "inventory": {}, "nearby": {"blocks": {}, "entities": [], "drops": []},
               "advancements": {"completed_count": 0}, "recent_steps": [], "reflex_alerts": []}
        d0 = policy.decide(st0)
        self.assertEqual(d0["skill"], "gather_block")
        self.assertFalse(calls[0]["thinking"])  # default latency-first mode
        self.assertEqual(policy.memory, ["出生点附近有白桦林"])
        policy.on_step_result(d0, {"ok": False, "error": "blocked_or_unreachable", "progress": {"detail": "too_high"}})
        # Step 1 (1 failure): thinking=False, history includes previous turn
        d1 = policy.decide({**st0, "step": 1})
        self.assertFalse(calls[1]["thinking"])
        self.assertGreaterEqual(len(calls[1]["messages"]), 5)
        policy.on_step_result(d1, {"ok": False, "error": "blocked_or_unreachable", "progress": {"detail": "still_blocked"}})
        # Two failures must not silently enable the slow provider mode.
        policy.decide({**st0, "step": 2})
        self.assertFalse(calls[2]["thinking"])
        # Explicit opt-in still permits the legacy diagnostic reasoning path.
        policy.enable_thinking = True
        policy.decide({**st0, "step": 3})
        self.assertTrue(calls[3]["thinking"])

    def test_v5_local_qwen_respects_private_server_capabilities(self):
        calls = []
        class FakeTeacher:
            def ask(self, model, system, state, *, max_tokens, thinking, messages):
                calls.append({"tokens": max_tokens, "thinking": thinking,
                              "messages": len(messages)})
                return {"thought": "谨慎巡视", "skill": "scan_surroundings",
                        "args": {"block_types": ["oak_log"], "radius": 12}}, {}

        policy = V5TeacherPolicy(teacher=FakeTeacher(), provider="local-qwen",
                                 max_tokens=768, history_turns=6)
        state = {"player": {"pos": [0, 64, 0]}, "inventory": {},
                 "nearby": {"blocks": {}, "entities": []},
                 "advancements": {}, "recent_steps": [], "reflex_alerts": []}
        for step in range(6):
            decision = policy.decide({**state, "step": step})
            self.assertEqual(decision["skill"], "scan_surroundings")
            policy.on_step_result(decision, {"ok": False, "error": "nothing_found"})
        self.assertEqual(policy.history_turns, 3)
        self.assertTrue(all(not call["thinking"] for call in calls))
        self.assertTrue(all(call["tokens"] <= 256 for call in calls))
        self.assertTrue(all(call["messages"] <= 12 for call in calls))

    def test_interact_world_dig_and_wait_primitives(self):
        state = {"blocks": {(1, 64, 0): "dirt", (1, 63, 0): "stone"}}
        mc = Mock()
        def fake_call(ep, body=None, method="POST"):
            if ep == "/get_block":
                return {"ok": True, "result": {"name": state["blocks"].get(tuple(body["pos"]), "air")}}
            if ep == "/dig":
                state["blocks"][tuple(body["pos"])] = "air"
                return {"ok": True, "result": {"dug": True, "gained": {"dirt": 1}}}
            if ep == "/status":
                return {"ok": True, "result": {"pos": [0.5, 64.0, 0.5], "time_of_day": 15000}}
            return {"ok": True, "result": {}}
        mc.call.side_effect = fake_call
        obs = {"player": {"pos": [0.5, 64.0, 0.5]}, "inventory": []}
        res_dig = interact_world(mc, obs, {"action": "dig", "pos": [1, 64, 0]})
        self.assertTrue(res_dig["ok"], res_dig)
        with patch("agent_v4.skills_world.time.sleep"):
            res_wait = interact_world(mc, obs, {"action": "wait", "seconds": 5})
        self.assertTrue(res_wait["ok"], res_wait)

    def test_decision_cycle_bypasses_rule_hijacks_in_v5_mode(self):
        runner = Mock()
        runner.policy_mode = "v5"
        runner.step_count = 3
        runner.recent_steps = []
        runner.policy.decide.return_value = {
            "reason": "llm choice", "skill": "explore_move", "args": {"direction": "east", "distance": 12}
        }
        compact = {"step": 3, "player": {"pos": [0, 64, 0], "day_phase": "night",
                                         "night_activity": {"mode": "seek"}}}
        dec = choose_next_decision(runner, {"player": compact["player"]}, compact, [])
        self.assertEqual(dec["skill"], "explore_move")
        runner.policy.decide.assert_called_once()

    def test_v5_dispatch_and_skills_preserve_gather_and_navigation_intent(self):
        from agent_v4.runner import AgentV4Runner
        from agent_v4.skills_resource import gather_block
        from agent_v4.skills_world import explore_move

        class Client:
            _agent_v4_emergency_shelter = {"phase": "work", "sealed": True}
            def call(self, _path, _body=None, *, method="POST"):
                return {"ok": True, "result": {}}
        mc = Client()
        runner = Mock()
        runner.mc, runner.policy_mode, runner.safety_cb = mc, "v5", None
        seen = []
        def capture(_mc, received, _args, *, reflex_cb=None):
            seen.append(received)
            return {"ok": True, "skill": "gather_block", "progress": {},
                    "error": None, "api_calls": 0, "elapsed_s": 0}
        with patch.dict("agent_v4.runner.SKILLS", {"gather_block": capture}, clear=True):
            result = AgentV4Runner.dispatch(runner, {"skill": "gather_block",
                "args": {"block_types": ["copper_ore"]}},
                {"player": {"pos": [0.5, 64, 0.5]}}, {"player": {}})
        self.assertTrue(result["ok"], result)
        self.assertTrue(seen[0]["_v5_mode"])

        state = {"_v5_mode": True, "player": {"pos": [0.5, 64, 0.5]}}
        result = gather_block(mc, state, {"block_types": []})
        self.assertEqual(result["error"], "invalid_args")
        self.assertEqual(result["progress"]["detail"], "invalid_block_types")

        result = explore_move(mc, state, {"direction": "invalid"})
        self.assertEqual(result["error"], "invalid_args")
        self.assertEqual(result["progress"]["detail"], "invalid_direction")

        # Explicit V5 upward intent in daylight can use the reversible exit
        # built by setup_shelter, without hijacking other destinations.
        state["player"]["time_of_day"] = 300
        with patch("agent_v4.shelter.emerge_emergency", return_value={"emerged": True}) as exit:
            self.assertEqual(explore_move(mc, state, {"direction": "up", "steps": 12}),
                             {"emerged": True})
            exit.assert_called_once()
            explore_move(mc, state, {"direction": "invalid"})
            exit.assert_called_once()


if __name__ == "__main__":
    unittest.main()


class BlockPhysicsAndReflexCooldownTests(unittest.TestCase):
    def test_block_physics_orthogonal_properties(self):
        from agent_v4.block_physics import (
            is_canopy, is_passable, is_removable, is_supportive,
        )
        # Leaves: supportive + removable + canopy, NOT passable
        for leaf in ("birch_leaves", "oak_leaves", "minecraft:spruce_leaves"):
            self.assertTrue(is_supportive(leaf))
            self.assertFalse(is_passable(leaf))
            self.assertTrue(is_removable(leaf))
            self.assertTrue(is_canopy(leaf))
        # Broad solid building/natural blocks
        for blk in ("oak_wood", "crimson_stem", "warped_hyphae", "glass",
                    "bricks", "white_wool", "iron_ore", "bedrock"):
            self.assertTrue(is_supportive(blk), blk)
            self.assertFalse(is_passable(blk), blk)
        self.assertFalse(is_removable("bedrock"))
        self.assertFalse(is_removable("obsidian"))
        # Non-supportive / hazardous / unknown blocks
        for bad in ("air", "short_grass", "water", "lava", "cactus",
                    "magma_block", "oak_fence", "unknown", None, ""):
            self.assertFalse(is_supportive(bad), repr(bad))

    def test_canopy_navigation_and_spatial_view_consistent(self):
        from agent_v4.skills_world import _Execution, _dry_segment
        from agent_v4.spatial_view import build_spatial_view

        class CanopyMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if y == 72:
                        return {"ok": True, "result": {"name": "birch_leaves"}}
                    return {"ok": True, "result": {"name": "air"}}
                return {"ok": True, "result": {}}

        mc = CanopyMC()
        sp = build_spatial_view(mc, {}, [-92.5, 73.0, -6008.5], {}, [], probe=True)
        self.assertTrue(sp["vertical"].get("on_canopy"))
        self.assertIn("open_flat", sp["cardinal"]["south"])
        ex = _Execution(mc, "explore_move", None)
        corridor = _dry_segment(ex, [-92.5, 73.0, -6008.5], [-92.5, None, -6006.5])
        self.assertGreaterEqual(len(corridor), 2)

    def test_safe_canopy_dig_underfoot_vs_lava_hazard(self):
        from agent_v4.skills_world import interact_world

        def run_dig(below_map):
            class DigMC:
                def call(self, path, body=None, method="POST"):
                    if path == "/get_block":
                        y = body["pos"][1]
                        return {"ok": True, "result": {"name": below_map.get(y, "air")}}
                    if path == "/dig":
                        below_map[body["pos"][1]] = "air"
                        return {"ok": True, "result": {"dug": "birch_leaves"}}
                    return {"ok": True, "result": {}}
            obs = {"player": {"pos": [0.5, 73.0, 0.5], "health": 20}, "inventory": {}}
            return interact_world(DigMC(), obs, {"action": "dig", "pos": [0, 72, 0]})

        # Safe drop onto grass_block 3 blocks below leaf
        res_ok = run_dig({72: "birch_leaves", 71: "air", 70: "air", 69: "grass_block"})
        self.assertTrue(res_ok["ok"], res_ok)
        # Unsafe drop into lava
        res_lava = run_dig({72: "birch_leaves", 71: "air", 70: "lava"})
        self.assertFalse(res_lava["ok"])
        self.assertEqual(res_lava["error"], "hazard_detected")
        # Unsafe drop into deep void (>5 blocks)
        res_void = run_dig({72: "birch_leaves"})
        self.assertFalse(res_void["ok"])
        self.assertEqual(res_void["error"], "hazard_detected")

    def test_reflex_weapon_attack_cooldown_ms(self):
        from agent_v4.reflex import ReflexController, weapon_attack_interval_ms

        self.assertEqual(weapon_attack_interval_ms("stone_axe"), 1250)
        self.assertEqual(weapon_attack_interval_ms("wooden_axe"), 1250)
        self.assertEqual(weapon_attack_interval_ms("iron_axe"), 1111)
        self.assertEqual(weapon_attack_interval_ms("diamond_axe"), 1000)
        self.assertEqual(weapon_attack_interval_ms("iron_sword"), 625)
        self.assertEqual(weapon_attack_interval_ms("stone_pickaxe"), 833)
        self.assertEqual(weapon_attack_interval_ms(None), 500)

        calls = []
        class CombatMC:
            def call(self, path, body=None, method="POST"):
                calls.append((path, body))
                if path == "/status":
                    return {"ok": True, "result": {"pos": [0, 64, 0], "health": 18}}
                return {"ok": True, "result": {"hits": 2}}

        obs = {
            "player": {"pos": [0, 64, 0], "health": 18, "food": 20, "held": "stone_axe"},
            "inventory": {"stone_axe": 1},
            "nearby_entities": [{"id": 99, "name": "zombie", "type": "hostile", "dist": 2.5, "pos": [2, 64, 0]}],
        }
        ReflexController(refresh=False).tick(CombatMC(), obs)
        atk_bodies = [b for p, b in calls if p == "/attack"]
        self.assertEqual(atk_bodies, [{"entity_id": 99, "max_hits": 2, "interval_ms": 1250}])


class OpenWaterRecoveryTests(unittest.TestCase):
    def test_open_water_swimmer_with_dirt_seeks_shore_immediately_with_few_probes(self):
        from agent_v4.skills_world import explore_move

        class OpenWaterMC:
            def __init__(self):
                self.pos = [-65.7, 62.2, -6006.7]
                self.in_water = True
                self.probes = 0
                self.controls = []

            def call(self, path, body=None, method="POST"):
                if path == "/status":
                    return {"ok": True, "result": {
                        "pos": list(self.pos), "in_water": self.in_water,
                        "submerged": False, "in_lava": False, "oxygen": 20,
                        "jumping": True, "on_ground": not self.in_water,
                    }}
                if path == "/posture":
                    return {"ok": True, "result": {}}
                if path == "/find_blocks":
                    return {"ok": True, "result": {"blocks": [
                        {"name": "grass_block", "pos": [-69, 62, -6007]},
                    ]}}
                if path == "/get_block":
                    self.probes += 1
                    x, y, z = body["pos"]
                    if x <= -69 and y <= 62:
                        return {"ok": True, "result": {"name": "grass_block"}}
                    if y <= 62 and x > -69:
                        return {"ok": True, "result": {"name": "water"}}
                    return {"ok": True, "result": {"name": "air"}}
                if path == "/control":
                    self.controls.append(body)
                    self.pos[0] -= 1.0
                    if self.pos[0] <= -68.5:
                        self.pos = [-68.5, 63.0, -6006.7]
                        self.in_water = False
                    return {"ok": True, "result": {}}
                return {"ok": True, "result": {}}

        mc = OpenWaterMC()
        obs = {
            "player": {"pos": list(mc.pos), "in_water": True, "submerged": False, "oxygen": 20},
            "inventory": {"dirt": 1},
        }
        res = explore_move(mc, obs, {"direction": "west", "steps": 8})
        self.assertTrue(res["ok"], res)
        self.assertGreaterEqual(len(mc.controls), 1)
        self.assertLess(mc.probes, 25, f"too many probes in open water: {mc.probes}")


class BlockCacheTests(unittest.TestCase):
    def test_minecraft_get_block_ttl_cache_and_write_invalidation(self):
        from shared.core import Minecraft

        mc = Minecraft(base="http://127.0.0.1:18900/api/v1")
        http_calls = []

        class FakeResp:
            ok = True
            status_code = 200
            def __init__(self, payload):
                self._payload = payload
            def json(self):
                return self._payload

        block_state = {"name": "birch_log"}

        def fake_request(method, url, headers=None, json=None, timeout=None):
            http_calls.append((url, json))
            if url.endswith("/get_block"):
                return FakeResp({"ok": True, "result": {"name": block_state["name"]}})
            if url.endswith("/dig"):
                block_state["name"] = "air"
                return FakeResp({"ok": True, "result": {"dug": "birch_log"}})
            return FakeResp({"ok": True, "result": {}})

        mc.session.request = fake_request

        # First read hits HTTP, second read hits cache
        r1 = mc.call("/get_block", {"pos": [10, 65, 20]})
        r2 = mc.call("/get_block", {"pos": [10, 65, 20]})
        self.assertEqual(r1["result"]["name"], "birch_log")
        self.assertEqual(r2["result"]["name"], "birch_log")
        self.assertEqual(len(http_calls), 1)
        self.assertEqual(mc.block_cache_hits, 1)

        # Digging adjacent or same cell invalidates 3x3x3 neighborhood
        mc.call("/dig", {"pos": [10, 65, 20]})
        r3 = mc.call("/get_block", {"pos": [10, 65, 20]})
        self.assertEqual(r3["result"]["name"], "air")
        self.assertEqual(len(http_calls), 3)


class ValuableDropPickupTests(unittest.TestCase):
    def test_drop_coordinate_survives_compact_observation(self):
        from agent_v4.obs_builder import _entities
        raw = {"nearby_entities": [{"id": 100402, "name": "item", "type": "item",
                                     "item": "raw_ironx1", "pos": [-50.35, 34.2, -5989.75]}]}
        _, drops = _entities(raw, [-49.5, 33.0, -5991.6])
        self.assertEqual(drops[0]["pos"], [-50.35, 34.2, -5989.75])

    def test_dig_returns_uncollected_drop_and_original_path_error(self):
        class OreMC:
            dug = False
            move_calls = 0

            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    return {"ok": True, "result": {"name": "air" if self.dug else "iron_ore"}}
                if path == "/dig":
                    self.dug = True
                    return {"ok": True, "result": {
                        "gained": {}, "pickup": {"status": "approach_failed",
                        "error_code": "path_not_found", "drop_pos": [-50.4, 34.2, -5989.7]}}}
                if path == "/move_to":
                    self.move_calls += 1
                return {"ok": True, "result": {}}

        mc = OreMC()
        obs = {"player": {"pos": [-49.5, 33, -5991.6], "health": 20},
               "inventory": {"stone_pickaxe": 1}}
        res = interact_world(mc, obs, {"action": "dig", "pos": [-51, 34, -5990]})
        self.assertTrue(res["ok"])
        self.assertTrue(res["progress"]["dug"])
        self.assertFalse(res["progress"]["collected"])
        self.assertEqual(res["progress"]["pickup"]["error_code"], "path_not_found")
        self.assertEqual(res["progress"]["uncollected_drop"]["pos"], [-50.4, 34.2, -5989.7])
        self.assertEqual(mc.move_calls, 0)

    def test_dig_iron_ore_auto_steps_to_collect_raw_iron(self):
        from agent_v4.skills_world import interact_world

        class OreMC:
            def __init__(self):
                self.dug = False
                self.moved = False
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    return {"ok": True, "result": {"name": "air" if self.dug else "iron_ore"}}
                if path == "/equip":
                    return {"ok": True, "result": {}}
                if path == "/dig":
                    self.dug = True
                    return {"ok": True, "result": {"dug": "iron_ore", "gained": {}}}
                if path == "/move_to":
                    self.moved = True
                    return {"ok": True, "result": {"pos": [0.5, 34.0, 0.5]}}
                if path == "/inventory":
                    items = [{"name": "stone_pickaxe", "count": 1}]
                    if self.moved:
                        items.append({"name": "raw_iron", "count": 1})
                    return {"ok": True, "result": {"items": items}}
                return {"ok": True, "result": {}}

        obs = {"player": {"pos": [0.5, 33.0, -1.5], "health": 20}, "inventory": {"stone_pickaxe": 1}}
        res = interact_world(OreMC(), obs, {"action": "dig", "pos": [0, 34, 0]})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["progress"]["gained"].get("raw_iron"), 1)
        self.assertTrue(res["progress"]["collected"])
        self.assertNotIn("uncollected_drop", res["progress"])




class GatherBlockStanceRingTests(unittest.TestCase):
    def test_gather_block_uses_diagonal_stance_when_tight_neighbors_have_low_leaves(self):
        from agent_v4.skills_resource import gather_block

        # Trunk at [5, 65, 0] on a 1-block mound; all 4 tight neighbors at y=65 have low
        # birch_leaves at y=66 (blocking head space at y=65) and grass_block at y=64
        # (blocking y=64), while diagonal [4, 64, 1] has open air and a clear ray to [5, 65, 0].
        tight_leaves = {(6, 66, 0), (4, 66, 0), (5, 66, 1), (5, 66, -1)}
        mound_grass = {(5, 64, 0), (6, 64, 0), (4, 64, 0), (5, 64, 1), (5, 64, -1)}

        class LeafyTreeMC:
            def __init__(self):
                self.pos = [0.5, 64.0, 0.5]
                self.dug = False
                self.logs = 0

            def call(self, path, body=None, method="POST"):
                if path == "/status":
                    return {"ok": True, "result": {
                        "pos": list(self.pos), "in_water": False, "submerged": False,
                        "in_lava": False, "on_ground": True, "ready": True, "alive": True,
                        "dimension": "overworld",
                    }}
                if path == "/inventory":
                    items = [{"name": "birch_log", "count": self.logs}] if self.logs else []
                    return {"ok": True, "result": {"items": items}}
                if path == "/find_blocks":
                    if self.dug:
                        return {"ok": True, "result": {"blocks": []}}
                    return {"ok": True, "result": {"blocks": [
                        {"name": "birch_log", "pos": [5, 65, 0], "dist": 4.7},
                    ]}}
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if (x, y, z) == (5, 65, 0):
                        return {"ok": True, "result": {
                            "name": "air" if self.dug else "birch_log",
                            "diggable": True, "harvest_tool_ok": True,
                        }}
                    if (x, y, z) == (5, 66, 0):
                        return {"ok": True, "result": {"name": "birch_log"}}
                    if (x, y, z) in tight_leaves:
                        return {"ok": True, "result": {"name": "birch_leaves"}}
                    if (x, y, z) in mound_grass or y <= 63:
                        return {"ok": True, "result": {"name": "grass_block"}}
                    return {"ok": True, "result": {"name": "air"}}
                if path == "/move_to":
                    self.pos = [body["x"], body.get("y", 64.0), body["z"]]
                    return {"ok": True, "result": {"pos": list(self.pos)}}
                if path == "/dig":
                    if body["pos"] == [5, 65, 0]:
                        self.dug = True
                        self.logs += 1
                    return {"ok": True, "result": {"dug": "birch_log", "gained": {"birch_log": 1}}}
                if path == "/get_entities":
                    return {"ok": True, "result": {"entities": []}}
                return {"ok": True, "result": {}}

        obs = {
            "player": {"pos": [0.5, 64.0, 0.5], "in_water": False, "submerged": False, "dimension": "overworld"},
            "inventory": {},
        }
        res = gather_block(LeafyTreeMC(), obs, {"block_types": ["birch_log"], "count": 1, "radius": 12})
        self.assertTrue(res["ok"], res)
        self.assertGreaterEqual(res["progress"]["gained"].get("birch_log", 0), 1)


class GatherDiversityAndLeafPrepTests(unittest.TestCase):
    def test_access_plans_diversifies_columns_so_blocked_tree_does_not_starve_open_tree(self):
        import time
        from agent_v4.reachability import cache_for
        from agent_v4.skills_resource import _access_plans, _Client

        blocks = [{"name": "birch_log", "pos": [3, 64 + i, 0]} for i in range(6)] + [
            {"name": "birch_log", "pos": [5, 64, 0]}
        ]

        class TwoTreeMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if x == 3 and 64 <= y <= 69 and z == 0:
                        return {"ok": True, "result": {"name": "birch_log"}}
                    if (x, y, z) == (5, 64, 0):
                        return {"ok": True, "result": {"name": "birch_log"}}
                    if abs(x - 3) <= 1 and abs(z) <= 1 and 64 <= y <= 70:
                        return {"ok": True, "result": {"name": "stone"}}
                    if y <= 63:
                        return {"ok": True, "result": {"name": "grass_block"}}
                    return {"ok": True, "result": {"name": "air"}}
                return {"ok": True, "result": {}}

        mc = TwoTreeMC()
        # The resource has first been approached: local stands, not remote
        # voxel speculation, now determine which tree is accessible.
        c = cache_for(mc, [4.5, 64.0, 0.5])
        from collections import Counter
        plans, _, probes = _access_plans(_Client(mc), blocks, [4.5, 64.0, 0.5], Counter(), 1, None, c, time.monotonic() + 5, max_probes=40)
        self.assertTrue(any(p["pos"] == [5, 64, 0] for p in plans), f"Tree B missed, plans={plans}, probes={probes}")

    def test_remote_soft_vegetation_prep_finds_adjacent_stand(self):
        import time
        from agent_v4.reachability import cache_for
        from agent_v4.skills_resource import _access_plans, _Client

        class RemoteLeafMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if (x, y, z) == (6, 64, 0):
                        return {"ok": True, "result": {"name": "birch_log"}}
                    if (x, y, z) == (5, 65, 0):
                        return {"ok": True, "result": {"name": "birch_leaves"}}
                    if (x, y, z) in {(7, 64, 0), (6, 64, 1), (6, 64, -1), (5, 64, 1), (5, 64, -1),
                                     (7, 64, 1), (7, 64, -1), (8, 64, 0), (6, 64, 2), (6, 64, -2)}:
                        return {"ok": True, "result": {"name": "stone"}}
                    if y <= 63:
                        return {"ok": True, "result": {"name": "grass_block"}}
                    return {"ok": True, "result": {"name": "air"}}
                return {"ok": True, "result": {}}

        mc = RemoteLeafMC()
        c = cache_for(mc, [0.5, 64.0, 0.5])
        blocks = [{"name": "birch_log", "pos": [6, 64, 0]}]
        from collections import Counter
        plans, rej, _ = _access_plans(_Client(mc), blocks, [0.5, 64.0, 0.5], Counter(), 1, None, c, time.monotonic() + 5)
        self.assertFalse(plans, "a distant resource must be approached before inspecting its stands")
        self.assertGreater(rej["needs_approach"],0)


class ShelterGradingAndHillsideTests(unittest.TestCase):
    def test_setup_shelter_falls_back_to_hillside_dug_in_home(self):
        from agent_v4.home_memory import current_home
        from agent_v4.shelter import setup_shelter

        class HillsideMC:
            def __init__(self):
                self.pos = [0.5, 64.0, 0.5]
                self.dug = set()
                self.placed = {}
                self.calls = []
                self.stock = {"cobblestone": 64, "stone_pickaxe": 1}

            def call(self, path, body=None, method="POST"):
                self.calls.append((path, body))
                if path == "/status":
                    return {"ok": True, "result": {
                        "pos": list(self.pos), "health": 20, "food": 20,
                        "in_water": False, "submerged": False, "in_lava": False,
                        "on_ground": True, "ready": True, "alive": True,
                        "dimension": "overworld", "time_of_day": 1000,
                    }}
                if path == "/inventory":
                    return {"ok": True, "result": {
                        "items": [{"name": k, "count": v} for k, v in self.stock.items()]
                    }}
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if (x, y, z) in self.placed:
                        return {"ok": True, "result": {"name": self.placed[(x,y,z)]}}
                    if (x, y, z) in self.dug:
                        return {"ok": True, "result": {"name": "air"}}
                    if z <= -1 and y <= 63:
                        return {"ok": True, "result": {"name": "water"}}
                    if y <= 63:
                        return {"ok": True, "result": {"name": "grass_block"}}
                    if z >= 1 and 64 <= y <= 67:
                        return {"ok": True, "result": {"name": "dirt"}}
                    return {"ok": True, "result": {"name": "air"}}
                if path == "/dig":
                    self.dug.add(tuple(body["pos"]))
                    return {"ok": True, "result": {"dug": "dirt", "gained": {"dirt": 1}}}
                if path == "/place":
                    q=tuple(body["pos"])
                    self.placed[q]=body["item"]
                    self.stock[body["item"]]-=1
                    return {"ok": True, "result": {"placed": body["item"]}}
                if path == "/equip":
                    return {"ok": True, "result": {}}
                if path == "/move_to":
                    self.pos = [body["x"], body.get("y", 64.0), body["z"]]
                    return {"ok": True, "result": {"pos": list(self.pos)}}
                return {"ok": True, "result": {}}

        mc = HillsideMC()
        obs = {
            "player": {"pos": [0.5, 64.0, 0.5], "health": 20, "food": 20,
                       "in_water": False, "submerged": False, "dimension": "overworld",
                       "time_of_day": 1000, "terrain": {"overhead_clear": True}},
            "inventory": dict(mc.stock),
        }
        res = setup_shelter(mc, obs, {})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["progress"].get("shelter_type"), "hillside_dug_in")
        self.assertGreaterEqual(res["progress"].get("dug_blocks", 0), 6)
        self.assertTrue(res["progress"].get("home_secure_now"),res)
        self.assertEqual(len(mc.placed),2)
        saved = current_home(mc, "overworld")
        self.assertIsNotNone(saved)
        self.assertEqual(saved.get("shelter_type"), "hillside_dug_in")
        # The obsolete, empirically ineffective carve entrypoint is disabled;
        # no construction write occurs even if an old policy calls it.
        mc_explicit = HillsideMC()
        explicit_obs = {**obs, "inventory": dict(mc_explicit.stock)}
        explicit = interact_world(mc_explicit, explicit_obs,
                                  {"action": "carve_shelter", "direction": "south"})
        self.assertFalse(explicit["ok"], explicit)
        self.assertEqual(explicit["progress"]["detail"], "carve_shelter_disabled")


class CanopyStanceAndLayeredLeavesTests(unittest.TestCase):
    def test_gather_block_never_plans_treetop_canopy_stand(self):
        import time
        from collections import Counter
        from agent_v4.reachability import cache_for
        from agent_v4.skills_resource import _access_plans, _Client

        # High log at [2, 68, 0] surrounded ONLY by birch_leaves at y=67 (treetop canopy).
        # _access_plans must NOT plan a stand on top of birch_leaves.
        class TreetopMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if (x, y, z) == (2, 68, 0):
                        return {"ok": True, "result": {"name": "birch_log"}}
                    if y == 67 and abs(x - 2) <= 2 and abs(z) <= 2:
                        return {"ok": True, "result": {"name": "birch_leaves"}}
                    if y <= 63:
                        return {"ok": True, "result": {"name": "grass_block"}}
                    return {"ok": True, "result": {"name": "air"}}
                return {"ok": True, "result": {}}

        mc = TreetopMC()
        c = cache_for(mc, [0.5, 64.0, 0.5])
        plans, _, _ = _access_plans(_Client(mc), [{"name": "birch_log", "pos": [2, 68, 0]}],
                                    [0.5, 64.0, 0.5], Counter(), 1, None, c, time.monotonic() + 5)
        self.assertEqual(plans, [], f"should never climb onto treetop leaves: {plans}")

    def test_gather_block_clears_low_leaves_under_upper_canopy_layer(self):
        import time
        from collections import Counter
        from agent_v4.reachability import cache_for
        from agent_v4.skills_resource import _access_plans, _Client

        # Trunk at [2, 64, 0]; player at [0.5, 64, 0.5]; [1, 65, 0] is low birch_leaves
        # AND [1, 66, 0] directly above it is ALSO birch_leaves (layered canopy).
        # Clearing [1, 65, 0] must be allowed because canopy leaves do not fall.
        class LayeredCanopyMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if (x, y, z) == (2, 64, 0):
                        return {"ok": True, "result": {"name": "birch_log"}}
                    if (x, y, z) in {(1, 65, 0), (1, 66, 0)}:
                        return {"ok": True, "result": {"name": "birch_leaves"}}
                    if (x, y, z) in {(3, 64, 0), (2, 64, 1), (2, 64, -1), (1, 64, 1), (1, 64, -1),
                                     (3, 64, 1), (3, 64, -1), (4, 64, 0), (2, 64, 2), (2, 64, -2)}:
                        return {"ok": True, "result": {"name": "stone"}}
                    if y <= 63:
                        return {"ok": True, "result": {"name": "grass_block"}}
                    return {"ok": True, "result": {"name": "air"}}
                return {"ok": True, "result": {}}

        mc = LayeredCanopyMC()
        c = cache_for(mc, [0.5, 64.0, 0.5])
        plans, rej, _ = _access_plans(_Client(mc), [{"name": "birch_log", "pos": [2, 64, 0]}],
                                      [0.5, 64.0, 0.5], Counter(), 1, None, c, time.monotonic() + 5)
        self.assertTrue(plans, f"should allow clearing low leaf under upper leaf canopy, rej={rej}")
        self.assertIn(("dig", (1, 65, 0), "birch_leaves", None), plans[0]["edits"])


class PartialGainDuskMapAndHistoryTests(unittest.TestCase):
    def test_gather_block_partial_gain_returns_ok_true_with_partial_flag(self):
        from agent_v4.skills_resource import gather_block

        class OneLogMC:
            def __init__(self):
                self.pos = [0.5, 64.0, 0.5]
                self.dug = False
                self.logs = 0

            def call(self, path, body=None, method="POST"):
                if path == "/status":
                    return {"ok": True, "result": {
                        "pos": list(self.pos), "in_water": False, "submerged": False,
                        "in_lava": False, "on_ground": True, "ready": True, "alive": True,
                        "dimension": "overworld",
                    }}
                if path == "/inventory":
                    items = [{"name": "birch_log", "count": self.logs}] if self.logs else []
                    return {"ok": True, "result": {"items": items}}
                if path == "/find_blocks":
                    if self.dug:
                        return {"ok": True, "result": {"blocks": []}}
                    return {"ok": True, "result": {"blocks": [{"name": "birch_log", "pos": [2, 64, 0], "dist": 1.6}]}}
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if (x, y, z) == (2, 64, 0):
                        return {"ok": True, "result": {"name": "air" if self.dug else "birch_log", "diggable": True, "harvest_tool_ok": True}}
                    if y <= 63:
                        return {"ok": True, "result": {"name": "grass_block"}}
                    return {"ok": True, "result": {"name": "air"}}
                if path == "/move_to":
                    self.pos = [body["x"], body.get("y", 64.0), body["z"]]
                    return {"ok": True, "result": {"pos": list(self.pos)}}
                if path == "/dig":
                    self.dug = True
                    self.logs += 1
                    return {"ok": True, "result": {"dug": "birch_log", "gained": {"birch_log": 1}}}
                if path == "/get_entities":
                    return {"ok": True, "result": {"entities": []}}
                return {"ok": True, "result": {}}

        obs = {"player": {"pos": [0.5, 64.0, 0.5], "in_water": False, "submerged": False, "dimension": "overworld"}, "inventory": {}}
        res = gather_block(OneLogMC(), obs, {"block_types": ["birch_log"], "count": 4, "radius": 12})
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["progress"].get("partial"))
        self.assertEqual(res["progress"]["gained"].get("birch_log"), 1)

    def test_spatial_view_includes_5x5_minimap_symbols(self):
        from agent_v4.spatial_view import build_spatial_view

        class MapMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if (x, y, z) == (1, 64, 0):
                        return {"ok": True, "result": {"name": "birch_log"}}
                    if (x, y, z) == (-1, 63, 0):
                        return {"ok": True, "result": {"name": "water"}}
                    if y <= 63:
                        return {"ok": True, "result": {"name": "grass_block"}}
                    return {"ok": True, "result": {"name": "air"}}
                return {"ok": True, "result": {}}

        sp = build_spatial_view(MapMC(), {}, [0.5, 64.0, 0.5], {}, [], probe=True)
        m = sp.get("map_5x5") or {}
        rows = m.get("rows") or []
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[2][2], "@")
        self.assertEqual(rows[2][3], "T")
        self.assertEqual(rows[2][1], "~")

    def test_v5_policy_default_history_turns_is_8(self):
        from agent_v4.policy_v5 import V5TeacherPolicy

        pol = V5TeacherPolicy(teacher=object())
        self.assertEqual(pol.history_turns, 8)


class SurfaceHintDenoiseAndOreVeinSweepTests(unittest.TestCase):
    def test_distant_high_logs_do_not_make_open_grassland_look_underground(self):
        # Official v17 steps 1-2: underfoot=grass_block, overhead=open_sky,
        # in_pit=False, yet a birch log above+15 created a shaft escape hint.
        from agent_v4.spatial_view import build_spatial_view

        class GrasslandMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    return {"ok": True, "result": {
                        "name": "grass_block" if body["pos"][1] <= 67 else "air"}}
                return {"ok": True, "result": {}}

        sp = build_spatial_view(GrasslandMC(), {}, [3.5, 68, -6134.5],
                                {"birch_log": [[12, 83, -6126]]}, [], probe=True)
        self.assertEqual(sp["vertical"]["underfoot"], "grass_block")
        self.assertEqual(sp["vertical"]["overhead"], "overhead_unverified")
        self.assertFalse(sp["vertical"]["in_pit"])
        self.assertNotIn("surface_hint", sp["vertical"])

    def test_open_roof_pit_keeps_factual_terrain_warning(self):
        from agent_v4.spatial_view import build_spatial_view

        class PitMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    x,y,z=body["pos"]
                    name = "stone" if y <= 67 or (y in (68,69) and (x,z) != (0,0)) else "air"
                    return {"ok": True, "result": {"name": name}}
                return {"ok": True, "result": {}}

        sp = build_spatial_view(PitMC(), {}, [0.5,68,0.5], {}, [], probe=True)
        self.assertTrue(sp["vertical"]["in_pit"])
        self.assertEqual(sp["vertical"]["overhead"], "overhead_unverified")
        self.assertIn("surface_hint", sp["vertical"])
        self.assertNotIn("explore_move", sp["vertical"]["surface_hint"])

    def test_surface_hint_silent_under_forest_canopy_and_active_under_solid_roof(self):
        from agent_v4.spatial_view import build_spatial_view

        class ForestMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if y == 63:
                        return {"ok": True, "result": {"name": "grass_block"}}
                    if (x, y, z) == (0, 68, 0):
                        return {"ok": True, "result": {"name": "birch_leaves"}}
                    return {"ok": True, "result": {"name": "air"}}
                return {"ok": True, "result": {}}

        sp_surface = build_spatial_view(
            ForestMC(), {}, [0.5, 64.0, 0.5],
            {"birch_log": [[2, 69, 0]]}, [], probe=True,
        )
        self.assertNotIn("surface_hint", sp_surface["vertical"])

        class CaveMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if y == 63 or y == 66:
                        return {"ok": True, "result": {"name": "stone"}}
                    return {"ok": True, "result": {"name": "air"}}
                return {"ok": True, "result": {}}

        sp_cave = build_spatial_view(CaveMC(), {}, [0.5, 64.0, 0.5], {}, [], probe=True)
        self.assertIn("surface_hint", sp_cave["vertical"])

    def test_dig_ore_vein_sweep_clears_connected_coal_ore_and_skips_underfoot(self):
        from agent_v4.skills_world import interact_world

        vein = {(1, 64, 0), (1, 65, 0), (2, 64, 0), (0, 63, 0)}

        class VeinMC:
            def __init__(self):
                self.dug = []
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    p = tuple(body["pos"])
                    if p in vein and list(p) not in self.dug:
                        return {"ok": True, "result": {"name": "coal_ore"}}
                    return {"ok": True, "result": {"name": "stone" if p[1] <= 63 else "air"}}
                if path == "/find_blocks":
                    return {"ok": True, "result": {"blocks": [{"name":"coal_ore","pos":[5,64,0]}]}}
                if path == "/equip":
                    return {"ok": True, "result": {}}
                if path == "/dig":
                    self.dug.append(list(body["pos"]))
                    return {"ok": True, "result": {"dug": "coal_ore", "gained": {"coal": 1}}}
                return {"ok": True, "result": {}}

        mc = VeinMC()
        obs = {"player": {"pos": [0.5, 64.0, 0.5], "health": 20}, "inventory": {"stone_pickaxe": 1}}
        res = interact_world(mc, obs, {"action": "dig", "pos": [1, 64, 0]})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["progress"]["gained"].get("coal"), 3)
        self.assertEqual(res["progress"].get("vein_blocks_dug"), 3)
        self.assertEqual(res["progress"]["discovered_ores"], {"coal_ore": [[5,64,0]]})
        self.assertNotIn([0, 63, 0], mc.dug)


class HuntingApproachAndObservationTests(unittest.TestCase):
    def test_distant_animal_approaches_first_and_does_not_blacklist_on_progress(self):
        from agent_v4.skills_world import combat_engage
        from agent_v4.reachability import cache_for

        class DistantPigMC:
            def __init__(self):
                self.calls = []
                self.pos = [1.6, 71.0, -6139.5]

            def call(self, path, body=None, method="POST"):
                self.calls.append((path, body))
                if path == "/move_to":
                    self.pos = [11.7, 78.0, -6124.9]
                    return {"ok": True, "result": {"pos": list(self.pos)}}
                if path == "/attack":
                    return {"ok": True, "result": {"hits": 0, "killed": False}}
                if path == "/status":
                    return {"ok": True, "result": {"pos": list(self.pos)}}
                if path == "/get_entities":
                    return {"ok": True, "result": {"entities": []}}
                if path == "/inventory":
                    return {"ok": True, "result": {"items": [{"name": "stone_axe", "count": 1}]}}
                return {"ok": True, "result": {}}

        mc = DistantPigMC()
        obs = {
            "player": {"pos": [1.6, 71.0, -6139.5], "health": 16},
            "inventory": {"stone_axe": 1},
            "nearby_entities": [{"id": 116, "name": "pig", "type": "animal", "dist": 22.3}],
        }
        res = combat_engage(mc, obs, {"mode": "attack", "entity_id": 116, "target_type": "pig"})
        paths = [p for p, _ in mc.calls]
        self.assertIn("/move_to", paths)
        self.assertLess(paths.index("/move_to"), paths.index("/attack"))
        self.assertTrue(res["progress"].get("approached"))
        self.assertFalse(cache_for(mc, [11.7, 78.0, -6124.9]).entity_blocked(116))

    def test_animal_follow_up_attack_finishes_panicking_mob(self):
        from agent_v4.skills_world import combat_engage

        class PanickingPigMC:
            def __init__(self):
                self.attacks = 0

            def call(self, path, body=None, method="POST"):
                if path == "/attack":
                    self.attacks += 1
                    if self.attacks == 1:
                        return {"ok": True, "result": {"hits": 2, "killed": False}}
                    return {"ok": True, "result": {"hits": 1, "killed": True}}
                if path == "/get_entities":
                    return {"ok": True, "result": {"entities": []}}
                if path == "/inventory":
                    return {"ok": True, "result": {"items": [{"name": "stone_axe", "count": 1}, {"name": "porkchop", "count": 2}]}}
                return {"ok": True, "result": {}}

        mc = PanickingPigMC()
        obs = {
            "player": {"pos": [0.5, 64.0, 0.5], "health": 20},
            "inventory": {"stone_axe": 1},
            "nearby_entities": [{"id": 7, "name": "pig", "type": "animal", "dist": 3.0}],
        }
        res = combat_engage(mc, obs, {"mode": "attack", "entity_id": 7, "target_type": "pig"})
        self.assertTrue(res["ok"], res)
        self.assertEqual(mc.attacks, 2)
        self.assertTrue(res["progress"]["killed"])
        self.assertEqual(res["progress"]["hits"], 3)

    def test_remote_24m_animal_gets_compass_and_dy_in_spatial_entities_rel(self):
        from agent_v4.obs_builder import build_compact_state

        class RemoteAnimalMC:
            base = "http://127.0.0.1:19024/api/v1"

            def call(self, path, body=None, method="POST"):
                if path == "/get_entities" and (body or {}).get("radius") == 24:
                    return {"ok": True, "result": {"entities": [
                        {"id": 116, "name": "pig", "type": "animal", "dist": 22.3, "pos": [12.0, 78.0, -6125.0]},
                    ]}}
                if path == "/get_block":
                    _, y, _ = body["pos"]
                    return {"ok": True, "result": {"name": "grass_block" if y <= 70 else "air"}}
                return {"ok": True, "result": {}}

        raw = {
            "player": {"pos": [1.6, 71.0, -6139.5], "health": 16, "food": 16, "dimension": "overworld"},
            "inventory": [],
            "nearby_entities": [],
        }
        cs = build_compact_state(RemoteAnimalMC(), raw, [], {}, [], None, 11, v5_mode=True)
        rels = cs["spatial"]["entities_rel"]
        self.assertTrue(any("pig(animal, id=116)" in r and "dy=+7" in r for r in rels), rels)


class StaircaseRepairVerticalPillarAndCorpseTests(unittest.TestCase):
    def test_ascend_staircase_prefers_shaft_dir_and_repairs_two_deep_missing_step(self):
        from agent_v4.staircase import ascend_staircase
        from agent_v4.reachability import cache_for

        class BrokenStepMC:
            def __init__(self):
                self.pos = [0.5, 64.0, 0.5]
                self.blocks = {
                    (0, 63, 0): "stone",
                    # South (0, +1) is the recorded shaft ascent dir, but its stair step
                    # at (0, 64, 1) and (0, 63, 1) was mined out (2-deep gap over stone at y=62).
                    (0, 62, 1): "stone",
                    (0, 63, 1): "air",
                    (0, 64, 1): "air",
                    (0, 65, 1): "air",
                    (0, 66, 1): "air",
                    (0, 67, 1): "stone",
                    # Other directions require digging solid rock walls.
                }
                self.placed = []

            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    p = tuple(body["pos"])
                    if p in self.blocks:
                        name = self.blocks[p]
                    elif p == (0, 66, 0):
                        name = "air"
                    elif p[1] <= 63:
                        name = "stone"
                    else:
                        name = "stone"
                    return {"ok": True, "result": {"name": name}}
                if path == "/place":
                    p = (body["x"], body["y"], body["z"])
                    self.blocks[p] = body["item"]
                    self.placed.append(p)
                    return {"ok": True, "result": {"placed": body["item"], "pos": list(p)}}
                if path == "/move_to":
                    self.pos = [body["x"] + 0.5, float(body["y"]), body["z"] + 0.5]
                    return {"ok": True, "result": {"pos": list(self.pos)}}
                return {"ok": True, "result": {}}

        mc = BrokenStepMC()
        res = ascend_staircase(
            mc, mc.pos, 65, {"cobblestone": 4, "stone_pickaxe": 1},
            cache_for(mc), None, max_steps=1, prefer_dir=(0, 1),
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["placed_supports"], 2)
        self.assertEqual(mc.placed, [(0, 63, 1), (0, 64, 1)])
        self.assertEqual(res["visited_cells"], [[0, 65, 1]])

    def test_vertical_escape_supports_underground_stone_y4_and_multi_step_pillar(self):
        import math
        from agent_v4.skills_world import _vertical_escape, _Execution

        class PillarMC:
            def __init__(self):
                self.pos = [0.5, 64.0, 0.5]
                self.blocks = {(0, 63, 0): "stone"}
                self.jumping = False

            def call(self, path, body=None, method="POST"):
                if path == "/status":
                    if self.jumping:
                        self.pos[1] = self.jump_base + 1.05
                    return {"ok": True, "result": {"pos": list(self.pos), "ready": True, "busy": False}}
                if path == "/get_block":
                    p = tuple(body["pos"])
                    # Solid stone at y>=68 (underground), air in [64..67]
                    default = "stone" if p[1] <= 63 or p[1] >= 68 else "air"
                    return {"ok": True, "result": {"name": self.blocks.get(p, default)}}
                if path == "/dig":
                    self.blocks[tuple(body["pos"])] = "air"
                    return {"ok": True, "result": {"dug": "stone"}}
                if path == "/posture":
                    self.jumping = bool((body or {}).get("jump"))
                    if self.jumping:
                        self.jump_base = math.floor(self.pos[1])
                    return {"ok": True, "result": {}}
                if path == "/place":
                    p = tuple(body["pos"])
                    self.blocks[p] = body["item"]
                    self.pos = [p[0] + 0.5, float(p[1] + 1), p[2] + 0.5]
                    self.jumping = False
                    return {"ok": True, "result": {"placed": body["item"], "pos": list(p)}}
                return {"ok": True, "result": {}}

        mc = PillarMC()
        obs = {"player": {"pos": [0.5, 64.0, 0.5]}, "inventory": {"cobblestone": 3, "stone_pickaxe": 1}}
        res = _vertical_escape(_Execution(mc, "explore_move", None), obs, mc.pos, max_steps=2)
        self.assertIsNotNone(res)
        self.assertEqual(res["steps_completed"], 2)
        self.assertEqual(res["placed_blocks"], 2)
        self.assertEqual(res["y_to"], 66)

    def test_recover_corpse_defaults_pos_uses_3d_moves_and_prioritizes_valuable_drops(self):
        import math
        from agent_v4.skills_world import interact_world

        class CorpseMC:
            def __init__(self):
                self.pos = [0.5, 70.0, 0.5]
                self.moves = []
                self.drops = [
                    {"id": 1, "item": "dirtx10", "dist": 1.5, "pos": [1.5, 70.0, 0.5]},
                    {"id": 2, "item": "stone_pickaxex1", "dist": 6.0, "pos": [4.5, 68.0, 0.5]},
                ]
                self.inv = []

            def call(self, path, body=None, method="POST"):
                if path == "/status":
                    return {"ok": True, "result": {"pos": list(self.pos)}}
                if path == "/get_entities":
                    return {"ok": True, "result": {"entities": list(self.drops)}}
                if path == "/move_to":
                    self.moves.append(dict(body))
                    self.pos = [body["x"], body.get("y", self.pos[1]), body["z"]]
                    kept = []
                    for d in self.drops:
                        if math.dist(self.pos, d["pos"]) <= 1.2:
                            name, cnt = d["item"].rsplit("x", 1)
                            self.inv.append({"name": name, "count": int(cnt)})
                        else:
                            kept.append(d)
                    self.drops = kept
                    return {"ok": True, "result": {"pos": list(self.pos)}}
                if path == "/inventory":
                    return {"ok": True, "result": {"items": list(self.inv)}}
                return {"ok": True, "result": {}}

        mc = CorpseMC()
        obs = {
            "player": {"pos": [0.5, 70.0, 0.5], "health": 20},
            "inventory": {},
            "last_death": {"pos": [2.0, 69.0, 0.5], "dropped_items_at": [2.0, 69.0, 0.5], "recoverable": True},
        }
        res = interact_world(mc, obs, {"action": "recover_corpse"})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["progress"]["picked_up"], {"stone_pickaxe": 1, "dirt": 10})
        self.assertEqual(res["progress"]["remaining_drops"], 0)
        # Valuable stone_pickaxe must be visited first with 3D y coordinate.
        self.assertEqual(mc.moves[0]["x"], 4.5)
        self.assertEqual(mc.moves[0]["y"], 68.0)
