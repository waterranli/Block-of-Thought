"""Offline regressions for V5 gather access, pickup and progress semantics."""
from __future__ import annotations

from collections import Counter
import math
import time
import unittest
from unittest.mock import Mock, patch

from harness.agent_v4 import skills_resource as sr
from harness.agent_v4.test_b3_skills_resource import FakeMC, obs
from harness.agent_v4.reachability import cache_for
from harness.agent_v4.resource_access import _dig_stance_reachable
from harness.agent_v4.resource_runtime import _resource_walk
from harness.agent_v4.policy_v5 import V5TeacherPolicy, _format_feedback
from harness.agent_v4.obs_builder import _recent_steps
from harness.agent_v4.resource_access import _prepare_access
from harness.agent_v4.resource_access import _recover_pickup
from harness.shared.core import Minecraft


class GatherCandidateTests(unittest.TestCase):
    def test_protected_near_candidate_does_not_hide_remote_candidate(self):
        # Reproduces the Step 83 control-flow failure without a game server.
        fake = FakeMC({"stone_pickaxe": 1}, [
            {"name": "stone", "pos": [0, 63, 0], "dist": 1},
            {"name": "stone", "pos": [7, 64, 0], "dist": 7},
        ])
        move = {"progress": {"to": [2.5, 64.0, .5], "moved": 2,
                             "distance_reduced": 2, "navigation_status": "progress"}}
        with patch.object(sr, "_access_plans",
                          return_value=([], Counter({"protected_support": 1}), 3)) as plan:
            with patch.object(sr, "_navigate", return_value=move) as navigate:
                out = sr.gather_block(fake, obs(), {
                    "block_types": ["stone"], "count": 1, "radius": 12})
        self.assertTrue(out["ok"], out)
        self.assertTrue(out["progress"]["partial"])
        self.assertEqual(out["progress"]["status"], "partial")
        self.assertEqual(out["progress"]["target_pos"], [7, 64, 0])
        self.assertEqual(out["progress"]["gained"], {})
        self.assertEqual(plan.call_count, 1)
        self.assertEqual([b["pos"] for b in plan.call_args.args[1]], [[0, 63, 0]])
        navigate.assert_called_once()
        self.assertNotIn("/dig", [call[0] for call in fake.calls])

    def test_remote_high_trunk_xy_arrival_is_not_harvest_completion(self):
        fake = FakeMC(blocks=[{"name": "oak_log", "pos": [0, 71, 0], "dist": 7}])
        horizontal_arrival = {
            "progress": {"to": [.5, 64.0, .5], "moved": 0,
                         "distance_reduced": 0, "navigation_status": "reached"}
        }
        with patch.object(sr, "_navigate", return_value=horizontal_arrival):
            out = sr.gather_block(fake, obs(), {
                "block_types": ["oak_log"], "count": 1, "radius": 12})
        self.assertFalse(out["ok"], out)
        self.assertEqual(out["progress"]["gained"], {})
        self.assertEqual(out["progress"]["next_step_hint"],
                         "needs_elevation_or_lower_resource")
        self.assertNotIn("/dig", [call[0] for call in fake.calls])

    def test_missing_pickaxe_does_not_walk_to_remote_ore(self):
        fake = FakeMC(blocks=[{"name": "iron_ore", "pos": [8, 64, 0]}])
        with patch.object(sr, "_navigate") as navigate:
            out = sr.gather_block(fake, obs(), {
                "block_types": ["iron_ore"], "count": 1, "radius": 12})
        self.assertFalse(out["ok"])
        self.assertEqual(out["progress"]["collection"]["hint"],
                         "craft_required_tool")
        navigate.assert_not_called()
        self.assertNotIn("/dig", [call[0] for call in fake.calls])


class GatherGeometryTests(unittest.TestCase):
    def test_clay_drop_name_is_the_vanilla_item_not_the_block(self):
        self.assertEqual(sr._DROPS.get("clay"), "clay_ball")
        class VanillaClayMC(FakeMC):
            def __init__(self):
                super().__init__()
                self.surface_y=64

            def call(self,endpoint,body=None,*,method="POST"):
                if endpoint=="/get_entities":
                    self.calls.append((endpoint,body,method))
                    return {"ok":True,"result":{"entities":[
                        {"id":73,"item":"clay_ballx4","pos":[1.5,64.0,.5]}]}}
                reply=super().call(endpoint,body,method=method)
                if endpoint=="/move_to":
                    self.stock["clay_ball"]+=4
                return reply

        fake=VanillaClayMC()
        progress={"pickup_recovery_attempts":0}
        with patch("harness.agent_v4.resource_access.time.sleep"):
            got=_recover_pickup(sr._Client(fake),time.monotonic(),
                                {sr._DROPS["clay"]},Counter(),[.5,64.0,.5],
                                None,None,time.monotonic()+10,progress)
        self.assertEqual(got["clay_ball"],4)
        self.assertEqual(progress["pickup_matched_entities"],1)
        self.assertNotIn("no_matching_drop",progress["pickup_rejections"])

    def test_water_edge_pickup_reobserves_drifting_drop_from_dry_stand(self):
        class DriftMC(FakeMC):
            def __init__(self):
                super().__init__(get_blocks={(2,63,1):"water"})
                self.surface_y=64
                self.drop=[2.5,64.6,1.4]
                self.moves=0

            def call(self,endpoint,body=None,*,method="POST"):
                if endpoint=="/get_entities":
                    self.calls.append((endpoint,body,method))
                    return {"ok":True,"result":{"entities":[
                        {"id":72,"item":"birch_logx1","pos":self.drop.copy()}]}}
                reply=super().call(endpoint,body,method=method)
                if endpoint=="/move_to":
                    self.moves+=1
                    if self.moves==1:
                        self.drop=[2.5,64.6,3.45]
                    elif math.dist(self.pos,self.drop)<1.25:
                        self.stock["birch_log"]+=1
                return reply

        fake=DriftMC()
        progress={"pickup_recovery_attempts":0}
        with patch("harness.agent_v4.resource_access.time.sleep"):
            got=_recover_pickup(sr._Client(fake),time.monotonic(),{"birch_log"},
                                Counter(),[.5,64.0,.5],None,None,
                                time.monotonic()+15,progress)
        self.assertEqual(got["birch_log"],1,(progress,fake.calls))
        self.assertGreaterEqual(progress.get("pickup_reobservations",0),1)
        self.assertGreaterEqual(len(progress.get("pickup_stand_checks",[])),2)
        self.assertEqual(progress["pickup_verified_gain"],{"birch_log":1})

    def test_underfoot_support_is_never_a_dig_target(self):
        fake = FakeMC(blocks=[{"name": "oak_log", "pos": [0,63,0]}])
        self.assertFalse(_dig_stance_reachable(
            sr._Client(fake), [.5,64.0,.5], [0,63,0]))
        plans,rejected,_ = sr._access_plans(
            sr._Client(fake),[fake.blocks[0]],[.5,64.0,.5],Counter(),1,{},
            cache_for(fake),time.monotonic()+10,max_probes=48)
        self.assertGreater(rejected["requires_sidestep"],0)
        self.assertTrue(plans,(plans,rejected))
        self.assertTrue(all(p["stand"]!=[.5,64.0,.5] for p in plans))
        self.assertNotIn("/dig", [call[0] for call in fake.calls])

    def test_underfoot_log_is_collected_only_after_verified_sidestep(self):
        fake = FakeMC(blocks=[{"name":"oak_log","pos":[0,63,0]}])
        out = sr.gather_block(fake,obs(),{
            "block_types":["oak_log"],"count":1,"radius":8})
        mutations = [(endpoint,body) for endpoint,body,_ in fake.calls
                     if endpoint in ("/move_to","/dig")]
        self.assertEqual([endpoint for endpoint,_ in mutations],
                         ["/move_to","/dig"])
        self.assertEqual(mutations[1][1]["pos"],[0,63,0])
        self.assertTrue(out["progress"]["goal_met"],out)
        self.assertEqual(out["progress"]["gained"],{"oak_log":1})

    def test_liquid_cover_rejects_access_planning(self):
        fake = FakeMC(blocks=[{"name": "oak_log", "pos": [2,64,0]}],
                      get_blocks={(2,65,0): "water"})
        plans,rejected,_ = sr._access_plans(
            sr._Client(fake),[fake.blocks[0]],[.5,64.0,.5],Counter(),1,{},
            cache_for(fake),time.monotonic()+10,max_probes=32)
        self.assertEqual(plans,[])
        self.assertGreater(rejected["water_or_unknown_above"],0)

    def test_safe_dig_from_three_blocks_does_not_require_pickup_stance(self):
        target = {"name": "oak_log", "pos": [3, 64, 0], "dist": 3}
        fake = FakeMC(blocks=[target])
        client = sr._Client(fake)
        player = [.5, 64.0, .5]
        self.assertTrue(_dig_stance_reachable(client, player, target["pos"]))
        plans, rejected, probes = sr._access_plans(
            client, [target], player, Counter(), 1, {},
            cache_for(fake, player), time.monotonic()+20, max_probes=64)
        self.assertTrue(any(p["stand"] == player for p in plans),
                        (plans, rejected, probes))
        # Being able to mine from here does not imply having reached the drop.
        with self.assertRaisesRegex(RuntimeError, "collection_budget"):
            _resource_walk(client, time.monotonic(), player, [3.5, 64, .5],
                           None, None, time.monotonic()+1)
        reached = _resource_walk(
            client, time.monotonic(), player, [3.5, 64, .5],
            None, None, time.monotonic()+1,
            arrival_check=lambda p: _dig_stance_reachable(client,p,target["pos"]))
        self.assertEqual(reached, player)

    def test_blocked_ray_prevents_dig_even_if_eye_distance_is_short(self):
        fake = FakeMC(blocks=[{"name": "oak_log", "pos": [3, 64, 0]}],
                      get_blocks={(1, 65, 0): "stone"})
        self.assertFalse(_dig_stance_reachable(
            sr._Client(fake), [.5, 64, .5], [3, 64, 0]))


class NoDropMC(FakeMC):
    """The block changes, but nothing enters the player's real inventory."""
    def call(self, endpoint, body=None, *, method="POST"):
        reply = super().call(endpoint,body,method=method)
        if endpoint == "/dig" and reply.get("ok"):
            gained = (reply.get("result") or {}).get("gained") or {}
            for name, count in gained.items():
                self.stock[name] -= count
            reply["result"]["gained"] = {}
        return reply


class GatherInventoryAndFeedbackTests(unittest.TestCase):
    def test_drop_in_pit_can_be_collected_from_safe_neighboring_stand(self):
        class PitMC(FakeMC):
            def __init__(self):
                super().__init__(get_blocks={(2,62,0):"air",(2,63,0):"air"})
                self.surface_y=64
                self.picked=False

            def call(self,endpoint,body=None,*,method="POST"):
                if endpoint=="/get_entities":
                    self.calls.append((endpoint,body,method))
                    return {"ok":True,"result":{"entities":[
                        {"id":42,"item":"oak_logx1","pos":[2.5,63.0,.5]}]}}
                reply=super().call(endpoint,body,method=method)
                if endpoint=="/move_to" and not self.picked and sum(
                    (self.pos[i]-[2.5,63.0,.5][i])**2 for i in range(3))<=1.55**2:
                    self.stock["oak_log"]+=1
                    self.picked=True
                return reply

        fake=PitMC()
        progress={"pickup_recovery_attempts":0}
        result=_recover_pickup(sr._Client(fake),time.monotonic(),
                               {"oak_log"},Counter(),[.5,64.0,.5],None,None,
                               time.monotonic()+15,progress)
        self.assertEqual(result["oak_log"],1)
        self.assertEqual(progress["pickup_verified_gain"],{"oak_log":1})
        self.assertEqual(progress["visible_drop_positions"][0]["id"],42)
        self.assertGreaterEqual(progress["pickup_recovery_attempts"],1)

    def test_verified_partial_gain_is_not_goal_completion(self):
        fake = FakeMC(blocks=[{"name": "oak_log", "pos": [2, 64, 0]}])
        out = sr.gather_block(fake, obs(), {
            "block_types": ["oak_log"], "count": 3, "radius": 8})
        self.assertEqual(out["progress"]["gained"], {"oak_log": 1})
        self.assertTrue(out["progress"]["partial"])
        self.assertFalse(out["progress"]["goal_met"])
        self.assertEqual(out["progress"]["remaining_count"], 2)
        self.assertEqual(out["progress"]["status"], "partial")

    def test_dug_log_without_drops_never_increments_verified_gain(self):
        fake = NoDropMC(blocks=[
            {"name": "oak_log", "pos": [2, y, 0]} for y in (64,65,66)])
        with patch("harness.agent_v4.resource_access.time.sleep"):
            out = sr.gather_block(fake, obs(), {
                "block_types": ["oak_log"], "count": 3, "radius": 8})
        self.assertGreaterEqual(out["progress"]["blocks_dug"],1,out)
        self.assertEqual(out["progress"]["gained"],{})
        self.assertFalse(out["progress"]["goal_met"])
        self.assertEqual(out["progress"]["status"], "partial")
        self.assertEqual(out["progress"]["remaining_count"],3)

    def test_rejection_reasons_reach_model_and_recent_context(self):
        decision={"skill":"gather_block","args":{"block_types":["oak_log"],"count":4}}
        result={"ok":False,"error":"blocked_or_unreachable","progress":{
            "status":"blocked","goal_met":False,"requested_count":4,
            "gained":{},"remaining_count":4,
            "access_rejections":{"protected_support":3,"candidate_budget":2},
            "pickup_rejections":{"pickup_support:air":2},
            "collection":{"last_error":"pickup_stance_unreached"}}}
        brief = _format_feedback(decision,result)
        self.assertIn("protected_support",brief)
        self.assertIn('"goal_met":false',brief)
        recent = _recent_steps([{"parsed_decision":decision,"skill_result":result}],
                               full_progress=True)
        self.assertEqual(recent[0]["progress"]["goal_met"],False)
        self.assertIn("candidate_budget",recent[0]["progress"]["access_rejections"])
        policy = V5TeacherPolicy.__new__(V5TeacherPolicy)
        policy._consecutive_failures=2
        policy._pending_turn=None
        policy.history_turns=0
        policy.on_step_result(decision, {**result,"ok":True,
             "progress":{**result["progress"],"status":"partial"}})
        self.assertEqual(policy._consecutive_failures,2)
        policy.on_step_result(decision,result)
        self.assertEqual(policy._consecutive_failures,3)


class GatherPreparationAndTelemetryTests(unittest.TestCase):
    def test_two_safe_leaf_edits_happen_without_full_replanning(self):
        fake = FakeMC(blocks=[
            {"name": "oak_leaves", "pos": [x,64,0]} for x in (1,2)])
        client = sr._Client(fake)
        player = [.5,64.0,.5]
        progress = {"preparation_dug":0,"preparation_placed":0}
        plan = {"block":"oak_log","prepare_stand":player,
                "edits":(("dig",(1,64,0),"oak_leaves",None),
                         ("dig",(2,64,0),"oak_leaves",None))}
        _prepare_access(client,plan,player,Counter(),None,
                        time.monotonic()+15,progress)
        self.assertEqual(progress["preparation_dug"],2)
        self.assertEqual([call[1]["pos"] for call in fake.calls
                          if call[0]=="/dig"],[[1,64,0],[2,64,0]])
        self.assertGreaterEqual(progress["preparation_elapsed_s"],0)

    def test_planning_reuses_cached_names_but_not_harvest_metadata(self):
        class CachedFakeMC(FakeMC):
            def cached_block_name(self, pos):
                p=tuple(pos)
                named=next((b["name"] for b in self.blocks
                           if tuple(b["pos"])==p),None)
                return self.get_blocks.get(p, named or (
                    "stone" if p[1]<64 else "air"))

        fake=CachedFakeMC(blocks=[{"name":"oak_log","pos":[3,64,0]}])
        client=sr._Client(fake)
        plans,_,probes=sr._access_plans(
            client,[fake.blocks[0]],[.5,64.0,.5],Counter(),1,{},
            cache_for(fake),time.monotonic()+10,max_probes=32)
        self.assertTrue(plans)
        self.assertEqual(probes,0, "Cached names must not exhaust the probe quota")
        self.assertEqual(len([c for c in fake.calls if c[0]=="/get_block"]),0)

    def test_waterlogged_cached_support_requires_full_physics_fact(self):
        class WaterloggedFakeMC(FakeMC):
            def cached_block_name(self, pos):
                q=tuple(pos)
                if q == (0,63,0):
                    return "oak_stairs"  # name-only observation is ambiguous
                if q == (3,64,0):
                    return "oak_log"
                return "stone" if q[1]<64 else "air"

            def call(self,endpoint,body=None,*,method="POST"):
                if endpoint=="/get_block" and tuple(body["pos"])==(0,63,0):
                    self.calls.append((endpoint,body,method))
                    return {"ok":True,"result":{"name":"oak_stairs",
                                                 "properties":{"waterlogged":True}}}
                return super().call(endpoint,body,method=method)

        fake=WaterloggedFakeMC(blocks=[{"name":"oak_log","pos":[3,64,0]}])
        client=sr._Client(fake)
        plans,rejected,_=sr._access_plans(
            client,[fake.blocks[0]],[.5,64.0,.5],Counter(),1,{},
            cache_for(fake),time.monotonic()+10,max_probes=40)
        self.assertGreater(rejected["no_safe_stance"],0)
        self.assertFalse(any(p["stand"]==[.5,64.0,.5] for p in plans))
        self.assertIn((0,63,0),[tuple(c[1]["pos"]) for c in fake.calls
                                  if c[0]=="/get_block"])

    def test_wire_http_and_cache_hit_counts_are_distinct(self):
        mc=Minecraft(base="https://example.com/api/v1")
        reply=Mock(ok=True)
        reply.json.return_value={"ok":True,"result":{"name":"stone"}}
        mc.session.request=Mock(return_value=reply)
        client=sr._Client(mc)
        client.call("/get_block",{"pos":[2,64,0]})
        client.call("/get_block",{"pos":[2,64,0]})
        out=sr._finish("gather_block",client,time.monotonic(),True,{})
        self.assertEqual(out["api_calls"],2)
        self.assertEqual(out["progress"]["http_requests"],1)
        self.assertEqual(out["progress"]["http_get_block"],1)
        self.assertEqual(out["progress"]["block_cache_hits"],1)

    def test_terrain_write_invalidates_cached_block_and_uses_new_wire_read(self):
        mc=Minecraft(base="https://example.com/api/v1")
        reply=Mock(ok=True)
        reply.json.return_value={"ok":True,"result":{"name":"stone"}}
        mc.session.request=Mock(return_value=reply)
        mc.call("/get_block",{"pos":[2,64,0]})
        mc.call("/get_block",{"pos":[2,64,0]})
        self.assertEqual(mc.http_endpoint_counts["/get_block"],1)
        mc.call("/dig",{"pos":[2,64,0]})
        mc.call("/get_block",{"pos":[2,64,0]})
        self.assertEqual(mc.http_endpoint_counts["/get_block"],2)


if __name__ == "__main__":
    unittest.main()
