"""V5.5 regression tests: Breadcrumb Trail, tread protection, loop_detected, post-iron unlock, spiral staircase."""
import json
import unittest
from types import SimpleNamespace

from agent_v4.obs_builder import build_compact_state
from agent_v4.trail_memory import TrailMemory, trail_for
from agent_v4.survival_guide import guide
from agent_v4.world_interact import interact_world


class _TreadTestMC:
    def call(self, path, body=None, *, method="POST"):
        if path == "/get_block":
            return {"ok": True, "result": {"name": "stone"}}
        if path == "/status":
            return {"ok": True, "result": {"pos": [10.5, 50.0, 10.5], "alive": True, "ready": True}}
        return {"ok": True, "result": {}}


class V55ComplexTerrainTests(unittest.TestCase):
    def test_breadcrumb_trail_prunes_loops_and_builds_reverse_hops(self):
        c = TrailMemory()
        # Walk down from surface (0,64,0) -> (15,52,0)
        for i in range(6):
            c.record_trail([i * 3.0, 64.0 - i * 2.0, 0.0], on_ground=True, in_water=False)
        self.assertEqual(len(c.trail), 6)
        # Take a side loop and return near waypoint 5 -> loop should prune
        c.record_trail([15.0, 54.0, 4.0], on_ground=True, in_water=False)
        c.record_trail([15.0, 54.0, 0.5], on_ground=True, in_water=False)
        self.assertEqual(len(c.trail), 6)
        # Reverse hops from bottom (15, 52, 0) should step upward toward surface (0, 64, 0)
        hops = c.breadcrumb_return_hops([15.0, 54.0, 0.0], max_hops=6)
        self.assertTrue(len(hops) >= 2)
        self.assertGreater(hops[-1][1], 54.0)

    def test_protected_tread_blocks_accidental_dig_underground(self):
        mc = _TreadTestMC()
        c = trail_for(mc)
        c.record_trail([11.5, 51.0, 10.5], on_ground=True, in_water=False)
        self.assertTrue(c.is_protected_tread([11, 50, 10]))
        obs = {"player": {"pos": [10.5, 50.0, 10.5], "dimension": "overworld"}}
        res = interact_world(mc, obs, {"action": "dig", "pos": [11, 50, 10]})
        self.assertFalse(res["ok"])
        self.assertEqual(res["progress"]["detail"], "protected_shaft_tread")

    def test_loop_detected_triggers_on_oscillation(self):
        mc = SimpleNamespace()
        raw_base = {
            "inventory": [{"name": "stone_pickaxe", "count": 1}],
            "nearby_entities": [],
            "visible_blocks": [],
            "advancements": [],
        }
        cs = None
        for i in range(9):
            z = -6165.6 if i % 2 == 0 else -6167.5
            raw = {**raw_base, "player": {"pos": [-231.5, 53.0, z], "health": 20, "food": 20,
                                          "dimension": "overworld", "time_of_day": 1000}}
            cs = build_compact_state(mc, raw, [], {}, [], None, step_idx=i, v5_mode=True)
        self.assertIn("loop_detected", cs)
        self.assertLess(cs["loop_detected"]["radius_m"], 4.0)
        self.assertLessEqual(len(json.dumps(cs, ensure_ascii=False)), 3500)

    def test_post_iron_unlocks_with_helmet_and_broken_pick_uses_iron_ingots(self):
        p = {"pos": [0.5, 64.0, 0.5], "health": 20, "food": 20, "dimension": "overworld"}
        # Iron helmet + iron pickaxe -> achievements (not stuck waiting for iron_boots!)
        s1 = guide({**p, "armor": ["iron_helmet"]}, {"iron_pickaxe": 1, "brown_wool": 3}, [])
        self.assertEqual(s1["current_stage"], "achievements")
        self.assertTrue(s1["milestones"]["iron_armor"])
        self.assertTrue(s1["milestones"]["wool_bed_ready"])
        # Broken pickaxe with 9 iron_ingot -> iron_development (craft iron_pickaxe, NOT stone_tools!)
        s2 = guide({**p, "armor": ["iron_helmet"]}, {"iron_ingot": 9}, [])
        self.assertEqual(s2["current_stage"], "iron_development")
        self.assertEqual(s2["remaining"], ["iron_pickaxe"])


    def test_loop_detected_suppressed_when_making_inventory_progress(self):
        c = TrailMemory()
        for i in range(9):
            c.record_trail([10.0 + (i % 2), 33.0, 10.0], on_ground=True, in_water=False,
                           progress_sig=(2, i, 0, 0, 0, 1, 0))
        self.assertIsNone(c.detect_loop())

    def test_water_escape_ignores_non_fire_alerts(self):
        from agent_v4.world_runtime import _Execution, _SURVIVAL_SKILL_INTERRUPTS
        ex = _Execution(SimpleNamespace(), "explore_move", None, interrupt_kinds=_SURVIVAL_SKILL_INTERRUPTS)
        ex.alerts.append({"kind": "drowning_rescue", "ok": True})
        should_interrupt = any(
            e.get("ok") is True and (e.get("kind") or e.get("type") or e.get("event")) in ex.interrupt_kinds
            for e in ex.alerts if isinstance(e, dict)
        )
        self.assertFalse(should_interrupt)

    def test_v5_inventory_priority_and_recent_steps_preserved_under_budget(self):
        class _MC:
            def call(self, path, payload=None, method="POST"):
                x, y, z = payload["pos"]
                if y >= 70:
                    return {"ok": True, "result": {"name": "air"}}
                if y in (69, 68):
                    return {"ok": True, "result": {"name": "grass_block" if y == 69 else "dirt"}}
                return {"ok": True, "result": {"name": "stone"}}
        mc = _MC()
        raw = {
            "player": {"pos": [282.5, 30.0, -105.5], "health": 20, "food": 20, "dimension": "overworld", "time_of_day": 16000},
            "inventory": {
                "cobblestone": 346, "granite": 53, "andesite": 46, "dirt": 43, "sand": 34, "diorite": 18, "gravel": 15,
                "iron_ingot": 8, "raw_iron": 6, "iron_pickaxe": 1, "coal": 12, "oak_log": 4, "stick": 4,
                "furnace": 1, "crafting_table": 1, "cooked_beef": 3, "torch": 8,
            },
            "nearby": {"blocks": {"iron_ore": [[286, 43, -98]], "coal_ore": [[280, 31, -104]], "oak_log": [[287, 69, -111]]}},
            "visible_blocks": [{"name": "iron_ore", "pos": [286, 43, -98]}],
        }
        recent = [
            {"skill": "explore_move", "args": {"direction": "up", "steps": 16}, "ok": True, "progress": {"climbed": 6, "steps_completed": 6}},
            {"skill": "interact_world", "args": {"action": "dig", "pos": [283, 30, -105]}, "ok": True, "progress": {"gained": {"cobblestone": 1}}},
            {"skill": "craft_chain", "args": {"item": "iron_pickaxe", "count": 1}, "ok": False, "error": "missing_materials"},
        ]
        cs = build_compact_state(mc, raw, recent, {}, [], None, 260, v5_mode=True)
        size = len(json.dumps(cs, ensure_ascii=False))
        self.assertLessEqual(size, 3500, f"compact_state too large: {size}")
        inv = cs["inventory"]
        for key in ("iron_ingot", "raw_iron", "iron_pickaxe", "coal", "oak_log", "stick", "furnace", "cooked_beef"):
            self.assertIn(key, inv, f"high-value item {key} lost from compact inventory: {inv}")
        self.assertGreaterEqual(len(cs["recent_steps"]), 2, f"recent_steps wiped: {cs['recent_steps']}")


    def test_v57_pre_mining_wood_reserve_and_iron_pick_wood_check(self):
        from agent_v4.survival_guide import guide
        surface_player = {"pos": [10, 70, 10], "health": 20, "food": 20, "terrain": {"state": "surface"}, "armor": []}
        # On surface with stone_pickaxe but 0 wood: still mining stage, wood_reserve_ok=False, goal mentions wood
        g1 = guide(surface_player, {"stone_pickaxe": 1}, [], table_nearby=True)
        self.assertEqual(g1["current_stage"], "mining")
        self.assertFalse(g1["milestones"]["wood_reserve_ok"])
        self.assertIn("原木", g1["current_goal"])
        # With 8 logs (32 planks eq): wood_reserve_ok=True
        g2 = guide(surface_player, {"stone_pickaxe": 1, "oak_log": 8}, [], table_nearby=True)
        self.assertTrue(g2["milestones"]["wood_reserve_ok"])
        # Underground with >=3 iron ingots, no pickaxe, and 0 wood/sticks -> return_surface (not stuck crafting)
        ug_player = {"pos": [10, 20, 10], "health": 20, "food": 20, "terrain": {"state": "underground"}, "armor": []}
        g3 = guide(ug_player, {"iron_ingot": 5}, [], table_nearby=True)
        self.assertEqual(g3["current_stage"], "return_surface")
        # With sticks available -> iron_development to craft iron_pickaxe
        g4 = guide(ug_player, {"iron_ingot": 5, "stick": 2}, [], table_nearby=True)
        self.assertEqual(g4["current_stage"], "iron_development")


    def test_v571_staircase_does_not_mask_need_better_tool_with_cobblestone_filler(self):
        from agent_v4.staircase import ascend_staircase
        from agent_v4.reachability import cache_for
        class _StoneBox:
            def call(self, path, payload=None, method="POST"):
                if path == "/get_block":
                    x, y, z = payload["pos"]
                    if (x, y, z) in {(0, 47, 0), (0, 48, 0)}:
                        return {"result": {"name": "air"}}
                    return {"result": {"name": "stone"}}
                return {"result": {}}
        mc = _StoneBox()
        res = ascend_staircase(
            mc, [0.5, 47.0, 0.5], 55, {"cobblestone": 300},
            cache_for(mc, [0.5, 47.0, 0.5]), lambda *a, **k: None,
            max_steps=4, allow_hand_dig=True, underground=True, hand_soil_only=True,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "need_better_tool")


    def test_v572_underground_no_pickaxe_low_wood_returns_surface_even_with_low_iron(self):
        from agent_v4.survival_guide import guide
        ug_player = {"pos": [234.5, 55.0, -84.5], "health": 20, "food": 18,
                     "terrain": {"state": "underground"}, "armor": []}
        g = guide(ug_player, {"iron_ingot": 2, "oak_planks": 1, "cobblestone": 300}, [], table_nearby=False)
        self.assertEqual(g["current_stage"], "return_surface")
        self.assertIn("explore_move", g["priority_hint"])


    def test_v58_underground_no_pickaxe_at_night_waits_for_dawn(self):
        from agent_v4.survival_guide import guide
        ug_night = {"pos": [234.5, 55.0, -84.5], "health": 20, "food": 18,
                    "day_phase": "night", "terrain": {"state": "underground"}, "armor": []}
        g = guide(ug_night, {"iron_ingot": 2, "oak_planks": 1, "cobblestone": 300}, [], table_nearby=False)
        self.assertEqual(g["current_stage"], "survival_base")
        self.assertIn("wait", g["priority_hint"])
        # Same state during day -> return_surface
        ug_day = {**ug_night, "day_phase": "day"}
        g2 = guide(ug_day, {"iron_ingot": 2, "oak_planks": 1, "cobblestone": 300}, [], table_nearby=False)
        self.assertEqual(g2["current_stage"], "return_surface")


    def test_v59_recent_steps_preserves_block_on_not_diggable_and_spatial_tags_far_vertical(self):
        class _MC:
            pass
        mc = _MC()
        raw = {
            "player": {"pos": [10.5, 20.0, 10.5], "health": 20, "food": 20, "dimension": "overworld", "time_of_day": 1000},
            "inventory": {"stone_pickaxe": 1, "cobblestone": 64},
            "nearby": {"blocks": {"oak_log": [[12, 68, 10]], "iron_ore": [[12, 10, 10]]}},
        }
        recent = [
            {"skill": "interact_world", "args": {"action": "dig", "pos": [11, 20, 10]},
             "ok": False, "error": "blocked_or_unreachable",
             "progress": {"detail": "not_diggable", "block": "air"}},
        ]
        cs = build_compact_state(mc, raw, recent, {}, [], None, 50, v5_mode=True)
        self.assertEqual(cs["recent_steps"][-1]["progress"].get("block"), "air")
        rel = cs["spatial"]["resources_rel"]
        self.assertIn("need_ascent", rel["oak_log"])
        self.assertIn("need_mine_down", rel["iron_ore"])


    def test_v510_shallow_two_block_burrow_with_side_pillar_when_unarmed_over_stone(self):
        from collections import Counter
        from agent_v4.shelter_emergency import _refuge_plan
        class _Ex:
            calls = 0
            def call(self, path, payload=None, method="POST"):
                x, y, z = payload["pos"]
                if y >= 70:
                    return {"name": "air"}
                if y in (69, 68):
                    return {"name": "grass_block" if y == 69 else "dirt"}
                return {"name": "stone"}
        class _MC2:
            def call(self, path, payload=None, method="POST"):
                x, y, z = payload["pos"]
                if y >= 70:
                    return {"ok": True, "result": {"name": "air"}}
                if y in (69, 68):
                    return {"ok": True, "result": {"name": "grass_block" if y == 69 else "dirt"}}
                return {"ok": True, "result": {"name": "stone"}}
        plan = _refuge_plan(_Ex(), _MC2(), [0, 70, 0], False, Counter())
        self.assertEqual(plan["root"], [0, 68, 0])
        self.assertEqual(plan["roof"], [0, 70, 0])
        self.assertEqual(len(plan["shaft"]), 2)
        self.assertEqual(len(plan["plugs"]), 2)
        self.assertEqual(plan["plugs"][-1], [0, 70, 0])
        self.assertEqual(plan["cover"], "dirt")
        self.assertTrue(plan["self_fund"])

    def test_v510_policy_history_dedup_and_three_repeat_circuit_breaker(self):
        from agent_v4.policy_v5 import V5TeacherPolicy
        same_call = json.dumps({"thought": "chop", "skill": "gather_block",
                                "args": {"block_types": ["acacia_log"], "count": 4, "radius": 24}})
        class _RepeatingTeacher:
            def ask(self, *a, **k):
                return same_call, {}
        pol = V5TeacherPolicy(teacher=_RepeatingTeacher(), provider="local-qwen", history_turns=3)
        st = {"step": 1, "player": {"pos": [0, 70, 0], "underground": False}}
        fail_res = {"ok": False, "error": "action_unverified", "progress": {"detail": "resource_approach_incomplete"}}
        for i in range(3):
            st["step"] = i
            dec = pol.decide(st)
            self.assertEqual(dec["skill"], "gather_block")
            pol.on_step_result(dec, fail_res)
        # History deduplicated repeated failing calls instead of filling all 3 slots with identical turns
        self.assertEqual(len(pol._history), 1)
        self.assertIn("已连续失败3次", pol._history[0][2])
        # 4th identical call trips circuit breaker -> explore_move away
        st["step"] = 3
        dec4 = pol.decide(st)
        self.assertEqual(dec4["skill"], "explore_move")
        self.assertEqual(dec4["args"]["distance"], 20)


if __name__ == "__main__":
    unittest.main()
