"""V4.4 survival-loop contracts, all offline and deterministic."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_v4.advancement_guide import recommend_next
from agent_v4.diagnostics import survival_stats, write_diagnostic_report
from agent_v4.obs_builder import build_compact_state
from agent_v4.recovery import _valid_recovery
from agent_v4.reflex import ReflexController, night_unarmed_unarmored
from agent_v4.skills_world import combat_engage, explore_move
from agent_v4.threats import assess_threats


class ShoreWorld:
    def __init__(self, wet=True):
        self.fail=wet
        self.wet=True
        self.pos=[.5,62,.5]
        self.calls=[]
    def call(self,path,body=None,*,method="POST"):
        self.calls.append((path,body))
        if path=="/get_block":
            x,y,z=body["pos"]
            return {"result":{"name":"sand" if x==1 and z==0 and y==62 else "air"}}
        if path=="/control":
            if not self.fail:
                self.wet=False
                self.pos=[1.5,63,.5]
            return {"result":{}}
        if path=="/status":
            return {"result":{"pos":self.pos[:],"in_water":self.wet,"submerged":False,
                              "on_ground":not self.wet,"ready":True,"alive":True,
                              "jumping":self.wet}}
        if path=="/find_blocks":
            return {"result":{"blocks":[]}}
        return {"result":{}}


class SafetyWorld:
    def __init__(self):
        self.calls = []

    def call(self, path, body=None, *, method="POST"):
        self.calls.append((path, body))
        if path == "/move_to":
            return {"result": {"pos": [10, 64, 0], "partial": False}}
        if path == "/inventory":
            return {"result": {"items": []}}
        return {"result": {}}


def observation(name="zombie", time=1000):
    return {"player": {"pos": [0, 64, 0], "health": 20,
                       "time_of_day": time, "armor": []},
            "inventory": {},
            "nearby_entities": [{"name": name, "id": 5, "type": "hostile",
                                 "pos": [2, 64, 0], "dist": 2}]}


class SurvivalLoopTests(unittest.TestCase):
    def test_reflex_does_not_chase_exposed_ranged_hostile_with_melee_attack(self):
        # Official V5 step 22: skeleton 12.7m away; a reflex /attack chased it,
        # taking the player from 15.9 to 4.9 HP before the next model turn.
        for distance in (12.7, 3.6):
            with self.subTest(distance=distance):
                mc = SafetyWorld()
                obs = observation("skeleton")
                obs["player"]["health"] = 16
                obs["inventory"] = {"stone_sword": 1}
                obs["nearby_entities"][0].update({"dist": distance,
                                                   "pos": [distance, 64, 0],
                                                   "exposed": True})
                threat = {"level": "immediate", "immediate_hostiles": obs["nearby_entities"],
                          "watched_hostiles": [], "recent_hurt": False}
                with patch("agent_v4.reflex.assess_threats", return_value=threat):
                    _, events = ReflexController(refresh=False).tick(mc, obs)
                self.assertTrue(any(e["kind"] == "hostile_outside_melee_reach"
                                    for e in events), events)
                self.assertNotIn("/attack", [p for p, _ in mc.calls])
                self.assertNotIn("/move_to", [p for p, _ in mc.calls])

    def test_reflex_still_defends_at_actual_melee_distance(self):
        mc = SafetyWorld()
        obs = observation("skeleton")
        obs["inventory"] = {"stone_sword": 1}
        obs["nearby_entities"][0]["exposed"] = True
        threat = {"level": "immediate", "immediate_hostiles": obs["nearby_entities"],
                  "watched_hostiles": [], "recent_hurt": False}
        with patch("agent_v4.reflex.assess_threats", return_value=threat):
            _, events = ReflexController(refresh=False).tick(mc, obs)
        self.assertTrue(any(e["kind"] == "hostile_attack" and e["ok"] for e in events), events)
        self.assertIn("/attack", [p for p, _ in mc.calls])

    def test_water_finds_verified_shore_and_rechecks_status(self):
        for wet in (True,False):
            with self.subTest(still_in_water=wet):
                mc=ShoreWorld(wet)
                result=explore_move(mc,{"player":{"pos":[.5,62,.5],"in_water":True}},
                                    {"direction":"west","distance":4})
                self.assertIn("/control",[p for p,_ in mc.calls])
                self.assertEqual(result["ok"],not wet,result)
                self.assertEqual(result["progress"]["still_in_water"],wet)
                self.assertEqual(result["progress"]["escaped_water"],not wet)

    def test_creeper_reflex_retreats_but_skill_preserves_model_attack(self):
        mc = SafetyWorld()
        obs = observation("creeper")
        threat = assess_threats(mc, obs)
        self.assertTrue(threat["immediate_hostiles"][0]["retreat_only"])
        with patch("agent_v4.reflex.assess_threats", return_value={
                "level": "immediate", "immediate_hostiles": obs["nearby_entities"],
                "watched_hostiles": [], "recent_hurt": False}):
            _, events = ReflexController(refresh=False).tick(mc, obs)
        self.assertTrue(any(e["kind"] == "hostile_retreat" for e in events))
        self.assertNotIn("/attack", [p for p, _ in mc.calls])
        mc2 = SafetyWorld()
        result = combat_engage(mc2, obs, {"mode": "attack", "entity_id": 5})
        self.assertIn("/attack", [p for p, _ in mc2.calls])
        self.assertNotEqual(result["progress"].get("mode"), "flee")

    def test_night_naked_respawn_retreats_and_blocks_corpse(self):
        obs = observation(time=17661)
        self.assertTrue(night_unarmed_unarmored(obs))
        mc = SafetyWorld()
        with patch("agent_v4.reflex.assess_threats", return_value={
                "level": "immediate", "immediate_hostiles": obs["nearby_entities"],
                "watched_hostiles": [], "recent_hurt": False}):
            _, events = ReflexController(refresh=False).tick(mc, obs)
        self.assertTrue(any(e["kind"] == "hostile_retreat" for e in events))
        self.assertNotIn("/attack", [p for p, _ in mc.calls])
        combat = SafetyWorld()
        combat_engage(combat, obs, {"mode": "attack", "entity_id": 5})
        self.assertIn("/attack", [p for p, _ in combat.calls])
        recovery = {"skill": "interact_world", "reason": "retrieve",
                    "args": {"action": "recover_corpse", "pos": [3, 64, 0]}}
        state = {**obs, "last_death": {"recoverable": True,
                                        "dropped_items_at": [3, 64, 0]}}
        self.assertFalse(_valid_recovery(recovery, state))

    def test_underwater_up_uses_dry_cave_exit_before_staircase(self):
        mc=ShoreWorld(False)
        with patch("agent_v4.skills_world.ascend_staircase") as ascend:
            result=explore_move(mc,{"player":{"pos":[.5,62,.5],"in_water":True,
                                              "terrain":{"state":"underground"}}},
                                {"direction":"up","distance":12})
        self.assertTrue(result["ok"],result)
        self.assertTrue(result["progress"]["escaped_water"])
        # Dry landing and return-to-surface are separate verified goals.
        ascend.assert_not_called()

    def test_underground_surface_needs_are_fact_based(self):
        class MiniMC:
            def call(self, path, body=None, **kwargs):
                return {"result": {"advancements": []}}

        raw = {"player": {"pos": [0, 85, 0], "in_water": True},
               "visible_blocks":[{"name":"stone","pos":[0,y,0]} for y in (87,88,89)],
               "inventory": {"oak_log": 1, "oak_planks": 3,
                             "bread": 1, "raw_iron": 6}}
        state = build_compact_state(MiniMC(), raw, [], {}, [], None, 1)
        self.assertTrue(state["player"]["underground"])
        self.assertEqual(state["player"]["surface_needs"],
                         ["wood", "food", "shelter", "iron_ready", "cave_water"])
        raw["player"] = {"pos": [0, 55, 0], "in_water": False}
        raw["visible_blocks"] = [{"name":"grass_block","pos":[0,54,0]}]+[{"name":"air","pos":[0,y,0]} for y in (57,58,59)]
        state = build_compact_state(MiniMC(), raw, [], {}, [], None, 2)
        self.assertFalse(state["player"]["underground"])
        self.assertEqual(state["player"]["surface_needs"], [])

    def test_iron_ingots_prioritize_tools_and_boots(self):
        completed = {"minecraft:story/mine_stone", "minecraft:story/upgrade_tools",
                     "minecraft:story/smelt_iron"}
        ranked = recommend_next(completed, {"iron_ingot": 7, "stick": 2},
                                "overworld", 5)
        self.assertEqual([r["id"] for r in ranked[:2]],
                         ["minecraft:story/iron_tools", "minecraft:story/obtain_armor"])
        self.assertIn("立即就地", ranked[0]["hint"])

    def test_surface_returns_do_not_count_respawn(self):
        rows = [{"timestamp": t, "step_idx": i,
                 "compact_state": {"player": {"pos": [0, y, 0],
                                              "in_water": wet,"terrain":{"state":terrain}}}}
                for i, (t, y, wet, terrain) in enumerate([
                    ("2026-11-26T00:00:01+00:00", 85, False,"underground"),
                    ("2026-11-26T00:00:02+00:00", 55, True,"surface"),
                    ("2026-11-26T00:00:03+00:00", 85, False,"underground"),
                    ("2026-11-26T00:00:05+00:00", 55, False,"surface")])]
        summary = {"events": [{"kind": "death_detected",
                               "time": "2026-11-26T00:00:04+00:00"}],
                   "run_id": "fixture", "duration_s": 10, "steps": 4,
                   "death_count": 1, "final_inventory": {}}
        self.assertEqual(survival_stats(rows, summary), {
            "in_water_steps": 1, "underground_steps": 2, "surface_returns": 1})
        with tempfile.TemporaryDirectory() as folder:
            write_diagnostic_report(summary, rows, folder)
            report = (Path(folder) / "DIAG_REPORT.md").read_text()
            self.assertIn("in_water_steps: 1", report)
            self.assertIn("underground_steps: 2", report)
            self.assertIn("surface_returns: 1", report)
            self.assertIn("#3", report)


if __name__ == "__main__":
    unittest.main()


class WaterPitWorld:
    """Deterministic public-API mock for a shore two or three blocks high."""
    def __init__(self, mode="cut", *, oxygen=20, submerged=False):
        self.mode=mode
        self.pos=[.5,60.3,.5]
        self.wet=True
        self.submerged=submerged
        self.oxygen=oxygen
        self.grounded=False
        self.jumping=True
        self.calls=[]
        self.blocks={}
        self.fail_control=False
        # The only feasible exit is east. Other adjacent columns are unknown,
        # which must never be interpreted as air.
        if mode=="cut":
            self.blocks.update({(1,y,0):"sand" for y in (59,60,61,62)})
            self.blocks[(1,63,0)]="air"
            self.blocks[(1,64,0)]="air"
        elif mode=="build":
            self.blocks.update({(1,59,0):"stone",(1,60,0):"water",
                                (1,61,0):"air",(1,62,0):"air",
                                (1,63,0):"air",(2,60,0):"stone"})
        elif mode=="falling":
            self.blocks.update({(1,y,0):"sand" for y in range(59,66)})
        self.blocks.update({(0,59,0):"water",(0,60,0):"water",
                            (0,61,0):"air",(0,62,0):"air",(0,63,0):"air"})
    def status(self):
        return {"pos":self.pos[:],"in_water":self.wet,"submerged":self.submerged,
                "on_ground":self.grounded,"jumping":self.jumping,"oxygen":self.oxygen,
                "ready":True,"alive":True,"health":20,"dimension":"overworld"}
    def call(self,path,body=None,*,method="POST"):
        self.calls.append((path,body))
        if path=="/status":
            return {"result":self.status()}
        if path=="/get_block":
            return {"result":{"name":self.blocks.get(tuple(body["pos"]))}}
        if path=="/find_blocks":
            return {"result":{"blocks":[]}}
        if path=="/posture":
            self.jumping=bool(body.get("jump"))
            return {"result":{}}
        if path=="/dig":
            q=tuple(body["pos"])
            self.blocks[q]="air"
            return {"result":{"dug":"sand"}}
        if path=="/place":
            self.blocks[tuple(body["pos"])]=body["item"]
            return {"result":{"placed":body["item"]}}
        if path=="/control":
            if not self.fail_control and (
                    self.blocks.get((1,60,0)) in ("sand","dirt") and
                    self.blocks.get((1,61,0))=="air" and self.blocks.get((1,62,0))=="air"):
                self.pos=[1.5,61,.5]
                self.wet=False
                self.grounded=True
            return {"result":{"pos":self.pos[:]}}
        if path=="/equip":
            return {"result":{}}
        raise AssertionError(path)
    def obs(self):
        return {"player":self.status(),"inventory":{"dirt":6}}
    def actions(self,path):
        return [b for p,b in self.calls if p==path]


class WaterRecoveryTests(unittest.TestCase):
    def test_cut_sand_wall_top_down_and_verify_landing(self):
        w=WaterPitWorld()
        result=explore_move(w,w.obs(),{"direction":"up"})
        self.assertTrue(result["ok"],result)
        self.assertTrue(result["progress"]["escaped_water"],result)
        self.assertEqual([b["pos"] for b in w.actions("/dig")],[[1,62,0],[1,61,0]])
        self.assertFalse(w.actions("/move_to"))
        self.assertEqual(result["progress"]["dug_blocks"],2)

    def test_build_supported_step_without_declaring_shore(self):
        from agent_v4.reachability import cache_for
        w=WaterPitWorld("build")
        r=explore_move(w,w.obs(),{"direction":"up"})
        self.assertTrue(r["ok"],r)
        self.assertTrue(r["progress"]["temporary_support"],r)
        self.assertFalse(r["progress"]["escaped_water"])
        self.assertEqual(w.actions("/place"),[{"item":"dirt","pos":[1,60,0]}])
        self.assertTrue(cache_for(w).water_active)
        self.assertIn((1,60,0),cache_for(w).water_supports)

    def test_no_unsafe_dig_below_unverified_sand(self):
        w=WaterPitWorld("falling")
        r=explore_move(w,w.obs(),{"direction":"up"})
        self.assertFalse(r["ok"],r)
        self.assertFalse(w.actions("/dig"))
        self.assertFalse(w.actions("/place"))

    def test_critical_air_never_edits_terrain(self):
        w=WaterPitWorld(oxygen=7,submerged=True)
        r=explore_move(w,w.obs(),{"direction":"up"})
        self.assertFalse(r["ok"],r)
        self.assertEqual(r["progress"]["navigation_status"],"deferred")
        self.assertFalse(w.actions("/dig"))
        self.assertFalse(w.actions("/place"))

    def test_transient_air_keeps_recovery_and_original_goal(self):
        from agent_v4.reachability import cache_for
        w=WaterPitWorld("falling")
        c=cache_for(w,w.pos)
        c.set_navigation([100.5,None,10.5],"overworld")
        c.water_active=True
        w.wet=False
        w.grounded=False
        r=explore_move(w,w.obs(),{"direction":"resume"})
        self.assertFalse(r["progress"]["escaped_water"])
        self.assertTrue(c.water_active)
        self.assertEqual(c.navigation["target"],[100.5,None,10.5])
        self.assertFalse(w.actions("/move_to"))

    def test_failed_shore_attempt_is_not_repeated(self):
        w=WaterPitWorld("cut")
        w.fail_control=True
        r=explore_move(w,w.obs(),{"direction":"up"})
        self.assertFalse(r["progress"]["escaped_water"])
        dig=w.actions("/dig")[:]
        self.assertEqual(len(dig),2)
        r=explore_move(w,w.obs(),{"direction":"up"})
        self.assertEqual(w.actions("/dig"),dig)
        self.assertFalse(r["progress"]["escaped_water"])
        self.assertLessEqual(r["progress"]["recovery_attempts"],3)

    def test_verified_land_clears_water_latch(self):
        from agent_v4.reachability import cache_for
        w=WaterPitWorld("cut")
        c=cache_for(w,w.pos)
        c.water_active=True
        w.pos=[1.5,63,.5];w.wet=False;w.grounded=True
        r=explore_move(w,w.obs(),{"direction":"up"})
        self.assertTrue(r["progress"]["escaped_water"],r)
        self.assertFalse(c.water_active)
        self.assertFalse(w.actions("/dig"))

    def test_public_api_parameters_only(self):
        w=WaterPitWorld("build")
        explore_move(w,w.obs(),{"direction":"up"})
        allowed={"/status":set(),"/get_block":{"pos"},"/find_blocks":{"types","radius","limit"},
                 "/posture":{"jump"},"/control":{"forward","jump","yaw","ms"},
                 "/place":{"item","pos"},"/dig":{"pos","collect"},"/equip":{"item","slot"}}
        for path,body in w.calls:
            self.assertIn(path,allowed)
            self.assertLessEqual(set(body or {}),allowed[path])
