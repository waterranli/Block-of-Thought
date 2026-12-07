import math
import unittest
from .resource_eval import collection_cost, collection_summary, gather_radius, geometry_rejection
from .skills_resource import gather_block
from .test_b3_skills_resource import FakeMC, obs
from .obs_builder import build_compact_state
from .test_b1_observations import FakeMinecraft, raw_example


class ResourceEvalTest(unittest.TestCase):
    def test_cost(self):
        player = [0, 64, 0]
        self.assertLess(collection_cost(player, [7, 64, 0]), collection_cost(player, [3, 60, 0]))
        self.assertGreater(collection_cost([0, 60, 0], [0, 59, 0], 64), collection_cost([0, 60, 0], [0, 59, 0]))
        self.assertEqual(gather_radius(128), 64)

    def test_geometry(self):
        player, high = [0, 20, 0], [0, 64, 0]
        self.assertEqual(geometry_rejection("oak_log", high, player, 64), "resource_above_player")
        summary = collection_summary("oak_log", [high], {tuple(high)}, player, 32)
        self.assertEqual(summary["candidates"], 0)
        self.assertEqual(summary["nearest_dy"], 44)

    def test_hillside_logs_remain_candidates_but_level_logs_cost_less(self):
        player=[0,64,0]
        level=[2,64,0]
        for dy in (6,8,10):
            hill=[2,64+dy,0]
            self.assertIsNone(geometry_rejection("birch_log",hill,player,32))
            self.assertIsNone(geometry_rejection("birch_log",hill,player,32,access=True))
            self.assertEqual(collection_summary("birch_log",[hill],{tuple(hill)},player,32)["candidates"],1)
            hint=collection_summary("birch_log",[hill,level],{tuple(hill),tuple(level)},player,32)
            self.assertEqual(hint["best_pos"],level)
            self.assertLess(collection_cost(player,level),collection_cost(player,hill))
        self.assertEqual(geometry_rejection("birch_log",[2,77,0],player,32),"resource_above_player")

    def test_skill_prefers_level_stone(self):
        fake = FakeMC({"stone_pickaxe": 1}, [
            {"name": "stone", "pos": [1, 60, 0], "dist": 4},
            {"name": "stone", "pos": [7, 64, 0], "dist": 7}])
        result = gather_block(fake, obs(), {"block_types": ["stone"], "count": 1})
        self.assertTrue(result["ok"], result)
        self.assertEqual([x[1]["pos"] for x in fake.calls if x[0] == "/dig"], [[7, 64, 0]])

    def test_gather_uses_section_pathfinder_with_correct_cache_interface(self):
        fake = FakeMC({"stone_pickaxe": 1}, [
            {"name": "stone", "pos": [7, 64, 0], "dist": 7}])
        fake._agent_v4_section_blocks = {(x, y, z): "stone" if y == 63 else "air"
                                         for x in range(-1, 10) for y in range(63, 67)
                                         for z in range(-2, 3)}
        fake._agent_v4_section_blocks[(7, 64, 0)] = "stone"
        result = gather_block(fake, obs(), {"block_types": ["stone"], "count": 1})
        self.assertTrue(result["ok"], result)
        self.assertTrue(any(p == "/dig" for p, _, _ in fake.calls))

    def test_high_log_not_blacklisted(self):
        fake = FakeMC({}, [{"name": "oak_log", "pos": [0, 70, 0], "dist": 6}])
        result = gather_block(fake, obs(), {"block_types": ["oak_log"], "count": 1})
        self.assertFalse(result["ok"])
        # An elevated log is not categorically excluded: a verified stand
        # is required. Failure does not blacklist the resource itself.
        self.assertFalse(any(p=="/dig" for p,_,_ in fake.calls))
        self.assertFalse(fake._agent_v4_reachability.block_blocked("oak_log", [0, 70, 0]))

    def test_historical_sample(self):
        raw = raw_example()
        raw["visible_blocks"] = [{"name": "oak_log", "pos": [11, 70, -5]}]
        state = build_compact_state(FakeMinecraft(), raw, [], {"found": {"oak_log": [[11, 64, -5]]}}, [], None, 0)
        hint = state["nearby"]["collection_hints"]["oak_log"]
        self.assertEqual(hint["observed"], 2)
        self.assertEqual(hint["candidates"], 1)
        self.assertEqual(hint["best_pos"], [11,70,-5])
        self.assertEqual(hint["constraints"], {"historical_only": 1})

    def test_refresh_before_next_dig(self):
        fake = FakeMC({"stone_pickaxe": 1}, [
            {"name": "stone", "pos": [1, 64, 0], "dist": 1},
            {"name": "stone", "pos": [2, 64, 0], "dist": 2}])
        result = gather_block(fake, obs(), {"block_types": ["stone"], "count": 2})
        self.assertTrue(result["ok"], result)
        calls = [x[0] for x in fake.calls]
        first = calls.index("/dig")
        self.assertIn("/status", calls[first+1:calls.index("/dig", first+1)])


class ResourceAccessWorld(FakeMC):
    def __init__(self, blocks, *, dirt=6, deferred=False, lose=False, cells=None):
        super().__init__({"stone_pickaxe":1,"dirt":dirt},blocks,get_blocks=cells)
        self.deferred=deferred
        self.lose=lose
        self.drops=[]
    def call(self,endpoint,body=None,*,method="POST"):
        if endpoint=="/place" and body and "pos" in body:
            self.calls.append((endpoint,body,method))
            self.stock[body["item"]]-=1
            self.get_blocks[tuple(body["pos"])]=body["item"]
            return {"result":{"placed":body["item"]}}
        if endpoint=="/dig" and (self.deferred or self.lose):
            b=next((b for b in self.blocks if b["pos"]==body["pos"]),None)
            if b:
                self.calls.append((endpoint,body,method))
                self.blocks.remove(b)
                self.get_blocks[tuple(b["pos"])]="air"
                if not self.lose:
                    self.drops=[{"id":1,"item":"cobblestonex1","pos":[b["pos"][0]+.5,b["pos"][1],b["pos"][2]+.5]}]
                return {"result":{"dug":b["name"],"gained":{}}}
        if endpoint=="/get_entities" and self.drops:
            self.calls.append((endpoint,body,method))
            return {"result":{"entities":self.drops[:]}}
        out=super().call(endpoint,body,method=method)
        if endpoint=="/move_to" and self.drops:
            if "entity_id" in body or math.dist(self.pos,self.drops[0]["pos"])<.8:
                self.stock["cobblestone"]+=1
                self.drops=[]
        return out


class AccessEconomicsTests(unittest.TestCase):
    def test_can_clear_harmless_leaf_canopy_before_harvesting_log(self):
        # A leaf is neither a falling block nor a dangerous unsupported roof.
        # The nearest stand has two stacked leaves with another leaf overhead.
        canopy={(x,y,z):"oak_leaves" for x,z in
                ((1,0),(3,0),(2,1),(2,-1)) for y in (64,65,66)}
        w=ResourceAccessWorld([{"name":"oak_log","pos":[2,64,0]}],cells=canopy)
        w.stock["stone_pickaxe"]=0
        r=gather_block(w,obs(),{"block_types":["oak_log"],"count":1})
        self.assertTrue(r["ok"],r)
        self.assertLessEqual(r["progress"].get("preparation_dug",0),4)
        self.assertEqual(r["progress"]["gained"].get("oak_log"),1)

    def test_safe_two_block_leaf_stand_preparation(self):
        # Standing at x=0, the first useful harvest cell is x=2, through air
        # at x=1. The previous 1.45-block cutoff rejected this despite the
        # leaves being within verified hand-dig range and no hazardous roof.
        canopy={(x,y,z):"oak_leaves" for x,z in
                ((2,0),(4,0),(3,1),(3,-1)) for y in (64,65,66)}
        w=ResourceAccessWorld([{"name":"oak_log","pos":[3,64,0]}],cells=canopy)
        w.stock["stone_pickaxe"]=0
        r=gather_block(w,obs(),{"block_types":["oak_log"],"count":1})
        self.assertTrue(r["ok"],r)
        self.assertLessEqual(r["progress"].get("preparation_dug",0),4)
        self.assertEqual(r["progress"]["gained"].get("oak_log"),1)

    def test_cost_respects_material_scarcity_tool_and_task(self):
        from .resource_eval import access_score, preparation_cost, mining_cost, resource_value
        plan={"block":"stone","item":"cobblestone","tool":"stone_pickaxe","stand":[.5,64,.5],
              "landing":[1.5,64,.5],"edits":(("place",(1,63,0),"dirt",None),)}
        self.assertGreater(preparation_cost(plan["edits"],{"dirt":1}),
                           preparation_cost(plan["edits"],{"dirt":12}))
        self.assertFalse(access_score(plan,[.5,64,.5],{"dirt":1},{},1)["worth_preparing"])
        self.assertTrue(access_score(plan,[.5,64,.5],{"dirt":12},{},1)["worth_preparing"])
        self.assertLess(mining_cost("stone","iron_pickaxe"),mining_cost("stone","wooden_pickaxe"))
        self.assertGreater(resource_value("stone","cobblestone",{},{"resource":"cobblestone","remaining":3}),
                           resource_value("stone","cobblestone",{},{}))
        self.assertGreater(access_score(plan,[.5,64,.5],{"dirt":6},{},4,quantity=4)["score"],
                           access_score(plan,[.5,64,.5],{"dirt":6},{},1)["score"])

    def test_unsafe_drop_rejected_without_build_material(self):
        w=ResourceAccessWorld([{"name":"stone","pos":[2,64,0]}],dirt=0,
                              cells={(2,y,0):"air" for y in (61,62,63)})
        r=gather_block(w,obs(),{"block_types":["stone"],"count":1})
        self.assertFalse(r["ok"],r)
        self.assertNotIn("/dig",[p for p,_,_ in w.calls])
        self.assertGreater(r["progress"]["collection"]["rejected"]["unsafe_drop_zone"],0)

    def test_safe_alternative_beats_costly_preparation(self):
        w=ResourceAccessWorld([{"name":"stone","pos":[2,64,0]},
                               {"name":"stone","pos":[3,64,1]}],dirt=1,
                              cells={(2,y,0):"air" for y in (61,62,63)})
        r=gather_block(w,obs(),{"block_types":["stone"],"count":1})
        self.assertTrue(r["ok"],r)
        self.assertEqual([b["pos"] for p,b,_ in w.calls if p=="/dig"],[[3,64,1]])
        self.assertFalse(any(p=="/place" for p,_,_ in w.calls))

    def test_build_catch_then_replan_and_dig(self):
        w=ResourceAccessWorld([{"name":"stone","pos":[2,64,0]}],
                              cells={(2,y,0):"air" for y in (61,62,63)})
        r=gather_block(w,obs(),{"block_types":["stone"],"count":1})
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["progress"]["preparation_placed"],1)
        self.assertEqual(r["progress"]["preparation_replans"],1)
        acts=[p for p,_,_ in w.calls]
        self.assertIn("/find_blocks",acts[acts.index("/place")+1:acts.index("/dig")])
        self.assertEqual(w.stock["dirt"],5)

    def test_pickup_real_drop_coordinates_and_verify_inventory(self):
        w=ResourceAccessWorld([{"name":"stone","pos":[2,64,0]}],deferred=True)
        r=gather_block(w,obs(),{"block_types":["stone"],"count":1})
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["progress"]["blocks_dug"],1)
        self.assertEqual(r["progress"]["pickup_failures"],1)
        self.assertEqual(r["progress"]["pickup_recovery_attempts"],1)
        self.assertEqual(r["progress"]["gained"],{"cobblestone":1})
        self.assertTrue(all(b.get("collect") is False for p,b,_ in w.calls if p=="/dig"))

    def test_two_no_yield_digs_stop_and_cache_area(self):
        from .reachability import cache_for
        w=ResourceAccessWorld([{"name":"stone","pos":[2,64,0]},
                               {"name":"stone","pos":[4,64,0]},
                               {"name":"stone","pos":[5,64,0]},
                               {"name":"stone","pos":[8,64,0]}],lose=True)
        r=gather_block(w,obs(),{"block_types":["stone"],"count":4})
        self.assertFalse(r["ok"],r)
        self.assertEqual(r["progress"]["blocks_dug"],2,r)
        self.assertEqual(r["progress"]["unrecovered_drops"],2)
        self.assertTrue(cache_for(w).block_blocked("pickup_region:cobblestone",(0,21,0)))

    def test_no_dig_when_actual_stance_not_reached(self):
        class Partial(ResourceAccessWorld):
            def call(self,path,body=None,*,method="POST"):
                if path=="/move_to":
                    self.calls.append((path,body,method))
                    return {"result":{"pos":self.pos[:],"partial":True}}
                return super().call(path,body,method=method)
        w=Partial([{"name":"stone","pos":[8,64,0]}])
        r=gather_block(w,obs(),{"block_types":["stone"],"count":1})
        self.assertFalse(r["ok"],r)
        self.assertFalse(any(p=="/dig" for p,_,_ in w.calls))


class AccessContinuityTests(unittest.TestCase):
    def test_no_exposed_stone_creates_bounded_prospect_action(self):
        from .reachability import cache_for
        w=FakeMC({"wooden_pickaxe":1},[])
        w._agent_v4_stage="stone_tools"
        task={"target":"stone_pickaxe","resource":"cobblestone_or_cobbled_deepslate","required":3,"remaining":3}
        cache_for(w,w.pos).active_task=task
        raw=obs({"wooden_pickaxe":1})
        r=gather_block(w,raw,{"block_types":["stone"],"count":3})
        self.assertFalse(r["ok"],r)
        access=r["progress"]["access"]
        self.assertEqual(access["mode"],"prospectable",r)
        self.assertEqual(access["next_args"],{"steps":6,"target_y":58})
        self.assertEqual(access["estimate"]["expected_yield"],0)
        self.assertFalse(any(p=="/dig" for p,_,_ in w.calls))

    def test_distant_candidates_are_not_blacklisted_by_unobserved_stands(self):
        from .reachability import cache_for
        from .skills_resource import _access_plans,_Client
        import time
        # Distant high candidates have unknown stands; V5 must not project a
        # remote access graph or blacklist them on that basis alone.
        w=FakeMC({"stone_pickaxe":1},[{"name":"stone","pos":[i,70,0]} for i in range(1,11)]+
                 [{"name":"stone","pos":[2,64,2]}])
        c=cache_for(w,w.pos)
        blocks=w.blocks[:]
        _access_plans(_Client(w),blocks,w.pos,w.stock,1,None,c,time.monotonic()+5)
        self.assertFalse(c.block_blocked("access_candidate:stone",blocks[0]["pos"]))
        self.assertFalse(c.block_blocked("stone",blocks[0]["pos"]))
        self.assertTrue(any(math.dist(w.pos,b["pos"])>4.5 for b in blocks))
        c.terrain_changed(blocks[0]["pos"])
        self.assertFalse(c.block_blocked("access_candidate:stone",blocks[0]["pos"]))

    def test_resource_access_obeys_hard_probe_budget(self):
        from .reachability import cache_for
        from .skills_resource import _access_plans, _Client
        import time
        w=FakeMC({},[{"name":"oak_log","pos":[i,65,0]} for i in range(2,12)])
        c=cache_for(w,w.pos)
        client=_Client(w)
        _,_,count=_access_plans(client,w.blocks,w.pos,w.stock,1,None,c,
                                time.monotonic()+5,max_probes=24)
        self.assertLessEqual(count,24)
        self.assertLessEqual(sum(endpoint=="/get_block" for endpoint,*_ in w.calls),24)

    def test_nonstone_resources_use_same_access_modes(self):
        from .resource_eval import access_transition
        p=[.5,64,.5]
        self.assertEqual(access_transition(["oak_log"],{},p,{},None,{},observed=0)["mode"],"relocate")
        self.assertEqual(access_transition(["iron_ore"],{},p,{},None,{"missing_tool":1},observed=1)["mode"],"prerequisite")
        self.assertEqual(access_transition(["dirt"],{},p,{},None,{},observed=15,pending=True)["mode"],"unknown")

    def test_waterlogged_resource_is_not_treated_as_dry(self):
        class Wet(ResourceAccessWorld):
            def call(self,path,body=None,*,method="POST"):
                out=super().call(path,body,method=method)
                if path=="/get_block" and body["pos"]==[2,64,0]:
                    out["result"]["properties"]={"waterlogged":True}
                return out
        w=Wet([{"name":"oak_log","pos":[2,64,0]}])
        r=gather_block(w,obs(),{"block_types":["oak_log"],"count":1})
        self.assertFalse(r["ok"])
        self.assertFalse(any(p=="/dig" for p,_,_ in w.calls))

    def test_preparation_budget_still_shared_for_all_materials(self):
        from .resource_eval import soft_vegetation,preparation_budget
        self.assertTrue(soft_vegetation("jungle_leaves"))
        self.assertFalse(soft_vegetation("gravel"))
        self.assertFalse(soft_vegetation("water"))
        self.assertGreaterEqual(preparation_budget("iron_ore")[0],preparation_budget("stone")[0])


class VegetationAccessTests(unittest.TestCase):
    def test_distinct_physical_semantics(self):
        from .resource_eval import DRY_PASSABLE,DROP_PASSABLE,RAY_PASSABLE,observed_material,preparation_cost
        from .skills_world import _nav_ground
        from .block_physics import is_passable
        for plant in ("wildflowers", "poppy", "pink_petals", "oak_sapling"):
            self.assertTrue(is_passable(plant), plant)
        for plant in ("wildflowers", "poppy", "pink_petals"):
            self.assertIn(plant, DRY_PASSABLE)
            self.assertIn(plant, DROP_PASSABLE)
            self.assertIn(plant, RAY_PASSABLE)
        for wet_or_solid in ("seagrass", "tall_seagrass", "water", "birch_leaves", "grass_block"):
            self.assertNotIn(wet_or_solid, DRY_PASSABLE)
        self.assertIn("vine",DRY_PASSABLE)
        self.assertIn("vine",DROP_PASSABLE)
        self.assertNotIn("vine",RAY_PASSABLE)
        self.assertFalse(_nav_ground("vine"))
        self.assertIn("leaf_litter",DRY_PASSABLE)
        self.assertIn("leaf_litter",DROP_PASSABLE)
        self.assertIn("leaf_litter",RAY_PASSABLE)
        self.assertFalse(_nav_ground("leaf_litter"))
        self.assertNotIn("jungle_leaves",DRY_PASSABLE)
        self.assertEqual(observed_material({"name":"vine","properties":{"waterlogged":True}}),"water")
        self.assertLess(preparation_cost([("dig",(1,64,0),"vine",None)],{}),1)

    def test_drop_passes_vine_but_not_water_or_unknown(self):
        from .resource_eval import DROP_PASSABLE,drop_landing
        from .skills_world import _nav_ground
        cells={(0,66,0):"vine",(0,65,0):"vine",(0,64,0):"air",(0,63,0):"dirt"}
        self.assertEqual(drop_landing((0,67,0),cells.get,_nav_ground,DROP_PASSABLE,5),[.5,64,.5])
        cells[(0,65,0)]="water"
        self.assertIsNone(drop_landing((0,67,0),cells.get,_nav_ground,DROP_PASSABLE,5))

    def test_wrapped_log_with_vines_in_body_cells(self):
        w=ResourceAccessWorld([{"name":"oak_log","pos":[2,64,0]}],
            cells={(0,64,0):"vine",(0,65,0):"vine",(1,64,0):"vine",
                   (1,65,0):"vine",(2,65,0):"vine"})
        r=gather_block(w,obs(),{"block_types":["oak_log"],"count":1})
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["progress"]["gained"],{"oak_log":1})
        # An unobstructed alternate stand is preferable to unnecessary clearing.
        self.assertTrue(all(b["pos"][1]>=64 for p,b,_ in w.calls if p=="/dig"))

    def test_collect_log_through_passable_wildflowers(self):
        w=ResourceAccessWorld([{"name":"oak_log","pos":[2,64,0]}],
            cells={(0,64,0):"wildflowers",(0,65,0):"wildflowers",
                   (1,64,0):"wildflowers",(1,65,0):"wildflowers",
                   (2,65,0):"wildflowers"})
        result=gather_block(w,obs(),{"block_types":["oak_log"],"count":1})
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["progress"]["gained"],{"oak_log":1})

    def test_preparation_reopens_pickup_cache_but_normal_dig_does_not(self):
        from .reachability import cache_for
        w=ResourceAccessWorld([])
        c=cache_for(w)
        c.mark_block("pickup_region:oak_log",(0,21,0))
        c.terrain_changed([1,64,1])
        self.assertTrue(c.block_blocked("pickup_region:oak_log",(0,21,0)))
        c.terrain_changed([1,64,1],prepared=True)
        self.assertFalse(c.block_blocked("pickup_region:oak_log",(0,21,0)))


    def test_full_ring_of_vines_can_be_prepared(self):
        cells={(2+dx,h,dz):"vine" for dx,dz in ((1,0),(-1,0),(0,1),(0,-1))
               for h in (64,65,66)}
        w=ResourceAccessWorld([{"name":"oak_log","pos":[2,64,0]}],cells=cells)
        r=gather_block(w,obs(),{"block_types":["oak_log"],"count":1})
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["progress"]["gained"].get("oak_log"),1)
        self.assertLessEqual(r["progress"]["preparation_dug"],4)
