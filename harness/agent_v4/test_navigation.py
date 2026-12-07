"""Public-API navigation regressions, using deterministic local observations."""
import math
import unittest
from unittest.mock import patch
from agent_v4.skills_world import explore_move, _vertical_escape, _Execution, _nav_walk
from agent_v4.reachability import cache_for, UnreachableCache
from agent_v4.terrain import mobility_state
from agent_v4.schema import detect_stuck_warning
from agent_v4.shaft_route import ensure_shaft, note_stair, return_targets
from agent_v4.spatial_view import build_spatial_view
from agent_v4.staircase import ascend_staircase
from agent_v4.home_memory import new_home, remember_home
from agent_v4.schema import validate_skill_call
from harness.shared.core import ServiceError, Minecraft


class World:
    def __init__(self, pos=(.5,64,.5), moves=(), blocks=None):
        self.pos=list(pos)
        self.moves=list(moves)
        self.blocks=blocks or {}
        self.calls=[]
        self.busy=None
    def call(self,path,body=None,**kwargs):
        self.calls.append((path,body))
        if path=="/status":
            return {"result":{"pos":self.pos[:],"ready":True,"alive":True,
                              "busy":self.busy,"dimension":"overworld"}}
        if path=="/move_to":
            if self.moves:
                change=self.moves.pop(0)
                if callable(change):
                    change=change(self,body)
                if isinstance(change,Exception):
                    raise change
                if change is not None:
                    self.pos=list(change)
                    return {"result":{"pos":self.pos[:],"partial":True}}
            self.pos=[body["x"],body.get("y",self.pos[1]),body["z"]]
            return {"result":{"pos":self.pos[:]}}
        if path=="/get_block":
            p=tuple(body["pos"])
            return {"result":{"name":self.blocks.get(p,"stone" if p[1]<64 else "air")}}
        if path=="/equip":
            return {"result":{}}
        if path=="/dig":
            self.blocks[tuple(body["pos"])]="air"
            return {"result":{}}
        if path=="/place":
            self.blocks[tuple(body["pos"])]=body["item"]
            return {"result":{}}
        if path=="/control" or path=="/posture":
            if body.get("jump"):
                self.pos[1]+=1.1
            return {"result":{}}
        raise AssertionError(path)
    def obs(self):
        return {"player":{"pos":self.pos[:],"dimension":"overworld"}}
    def requests(self):
        return [b for p,b in self.calls if p=="/move_to"]


class CachedWorld(World):
    """Real shared voxel-cache methods with deterministic in-memory API."""
    cached_block_name=Minecraft.cached_block_name
    remember_block_name=Minecraft.remember_block_name
    invalidate_block_cache=Minecraft.invalidate_block_cache
    _extract_block_key=staticmethod(Minecraft._extract_block_key)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._block_cache={}
        self.block_cache_ttl=15.0

    def call(self,path,body=None,**kwargs):
        if path=="/place" and "pos" not in body:
            body={**body,"pos":[body["x"],body["y"],body["z"]]}
        reply=super().call(path,body,**kwargs)
        if path=="/get_block":
            self.remember_block_name(body["pos"],reply["result"]["name"])
        # Deliberately don't auto-invalidate: the stair executor must do it.
        return reply


class TwoCellPillarWorld(CachedWorld):
    """Only two standable columns; reject unsupported or self-colliding edits."""
    def __init__(self):
        walls={(x,y,z):"bedrock" for x in range(-2,4) for z in range(-2,3)
               for y in range(64,78) if (x,z) not in ((0,0),(1,0))}
        super().__init__(blocks=walls)
        self.clock=0.0
        self.block_cache_ttl=200

    def block(self,pos):
        return self.blocks.get(pos,"stone" if pos[1]<64 else "air")

    def call(self,path,body=None,**kwargs):
        if path=="/place":
            q=(body["x"],body["y"],body["z"])
            here=tuple(map(math.floor,self.pos))
            if (q in (here,(here[0],here[1]+1,here[2])) or
                    self.block(q)!="air" or self.block((q[0],q[1]-1,q[2])) not in ("stone","cobblestone")):
                raise AssertionError("invalid_support_or_self_collision")
        if path=="/move_to":
            q=(body["x"],body["y"],body["z"])
            if (self.block((q[0],q[1]-1,q[2])) not in ("stone","cobblestone") or
                    self.block(q)!="air" or self.block((q[0],q[1]+1,q[2]))!="air"):
                raise AssertionError("unsupported_or_obstructed_stair_move")
        self.clock+=.4
        return super().call(path,body,**kwargs)


class NavigationTests(unittest.TestCase):
    def test_two_column_alternating_pillar_reaches_six_blocks(self):
        w=TwoCellPillarWorld()
        r=ascend_staircase(w,w.pos,70,{"cobblestone":12},cache_for(w),None,
                           max_steps=6,prefer_dir=(1,0))
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["steps_completed"],6)
        self.assertEqual(r["placed_blocks"],11)
        self.assertEqual(r["visited_cells"],[[1,65,0],[0,66,0],[1,67,0],
                                             [0,68,0],[1,69,0],[0,70,0]])
        self.assertEqual(sum(p=="/place" for p,_ in w.calls),11)

    def test_two_column_pillar_respects_stock_and_external_deadline(self):
        low=TwoCellPillarWorld()
        partial=ascend_staircase(low,low.pos,70,{"cobblestone":10},cache_for(low),None,
                                 max_steps=6,prefer_dir=(1,0))
        self.assertTrue(partial["ok"],partial)
        self.assertLess(partial["steps_completed"],6)
        self.assertLessEqual(partial["placed_blocks"],10)
        for limit,full in ((None,False),(100.0,True)):
            w=TwoCellPillarWorld()
            with patch("agent_v4.staircase.time.monotonic",side_effect=lambda:w.clock):
                r=ascend_staircase(w,w.pos,70,{"cobblestone":12},cache_for(w),None,
                                   max_steps=6,prefer_dir=(1,0),deadline=limit)
            self.assertEqual(r["steps_completed"]==6,full,r)
            if not full:self.assertEqual(r["error"],"navigation_budget")

    def test_six_step_stair_ascent_reuses_heading_and_voxels(self):
        stairs={(n,63+n,0):"stone" for n in range(1,7)}
        baseline=World(blocks=stairs.copy())
        old_reads=ascend_staircase(baseline,baseline.pos,70,{"stone_pickaxe":1},
                                   cache_for(baseline),None,max_steps=6)
        self.assertEqual(old_reads["steps_completed"],6)
        direct=CachedWorld(blocks=stairs.copy())
        cached_reads=ascend_staircase(direct,direct.pos,70,{"stone_pickaxe":1},
                                     cache_for(direct),None,max_steps=6,prefer_dir=(1,0))
        self.assertEqual(cached_reads["steps_completed"],6)
        self.assertLess(sum(p=="/get_block" for p,_ in direct.calls),
                        .7*sum(p=="/get_block" for p,_ in baseline.calls))
        w=CachedWorld(blocks=stairs.copy(),moves=[ServiceError("path_not_found")])
        obs=w.obs();obs["inventory"]={"stone_pickaxe":1}
        with patch("agent_v4.skills_world.terrain_state",return_value={"state":"underground"}):
            result=explore_move(w,obs,{"direction":"up","steps":6})
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["progress"]["steps_completed"],6)
        self.assertEqual(result["progress"]["climbed"],6)
        self.assertEqual(w.pos[1],70)
        self.assertLess(sum(p=="/get_block" for p,_ in w.calls),40)

    def test_stair_dig_invalidates_cached_solid(self):
        w=CachedWorld(blocks={(0,66,0):"stone",(1,64,0):"stone"})
        result=ascend_staircase(w,w.pos,65,{"stone_pickaxe":1},
                                cache_for(w),None,max_steps=1,prefer_dir=(1,0))
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["dug_blocks"],1)
        self.assertEqual(w.cached_block_name((0,66,0)),"air")

    def test_stair_placement_invalidates_cached_air(self):
        w=CachedWorld(blocks={(1,63,0):"stone",(1,64,0):"air"})
        result=ascend_staircase(w,w.pos,65,{"cobblestone":1,"stone_pickaxe":1},
                                cache_for(w),None,max_steps=1,prefer_dir=(1,0))
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["placed_blocks"],1)
        self.assertEqual(w.cached_block_name((1,64,0)),"cobblestone")

    def test_one_block_goal_cannot_succeed_without_any_move(self):
        # Official daylight run 20261129T045048Z step_idx=3: a one-cell
        # request was reported reached with 0 segments, 0 API, 0m movement.
        w=World(pos=(26.5,72,-6132.5))
        r=explore_move(w,w.obs(),{"direction":"east","distance":1})
        self.assertTrue(r["ok"],r)
        self.assertTrue(r["progress"]["reached"])
        self.assertGreaterEqual(r["progress"]["moved"],.5)
        self.assertGreaterEqual(len(w.requests()),1)
        self.assertEqual(w.requests()[0]["range"],0)

        stuck=World(pos=(26.5,72,-6132.5),moves=[[26.5,72,-6132.5]]*20)
        failed=explore_move(stuck,stuck.obs(),{"direction":"east","distance":1})
        self.assertFalse(failed["ok"],failed)
        self.assertFalse(failed["progress"]["reached"])
        self.assertEqual(failed["progress"]["moved"],0)
        self.assertGreaterEqual(len(stuck.requests()),1)

    def test_up_under_solid_roof_skips_downward_pathfinder_detour(self):
        # Official step 31: a move_to targeting two blocks overhead made the
        # bot descend twelve blocks and move sixteen blocks sideways.
        w=World(pos=(.5,64,.5),moves=[[16.5,52,.5]],
                blocks={(0,66,0):"grass_block"})
        def ascend(client,pos,*args,**kwargs):
            w.pos=[.5,65,.5]
            return {"ok":True,"y_from":64,"y_to":65,
                    "steps_completed":1,"error":None}
        with (patch("agent_v4.skills_world.ascend_staircase",side_effect=ascend),
              patch("agent_v4.skills_world.terrain_state",
                    return_value={"state":"underground"})):
            result=explore_move(w,w.obs(),{"direction":"up","steps":6})
        self.assertTrue(result["ok"],result)
        self.assertEqual(w.pos,[.5,65,.5])
        self.assertEqual(w.requests(),[])
        self.assertIn("/get_block",[p for p,_ in w.calls])

    def test_up_with_clear_roof_still_uses_official_pathfinder(self):
        w=World(pos=(.5,64,.5),moves=[[.5,66,.5]])
        with patch("agent_v4.skills_world.ascend_staircase") as ascend:
            result=explore_move(w,w.obs(),{"direction":"up","steps":6})
        self.assertTrue(result["ok"],result)
        self.assertEqual(w.pos,[.5,66,.5])
        self.assertEqual(len(w.requests()),1)
        ascend.assert_not_called()

    def test_long_goal_uses_bounded_segments(self):
        w=World()
        r=explore_move(w,w.obs(),{"x":300,"z":0})
        self.assertTrue(r["ok"],r)
        self.assertFalse(r["progress"]["reached"])
        self.assertEqual(r["progress"]["navigation_status"],"progress")
        self.assertLessEqual(len(w.requests()),3)
        old=.5
        for b in w.requests():
            self.assertLessEqual(abs(b["x"]-old),20.01)
            old=b["x"]
        self.assertGreater(r["progress"]["distance_after"],200)

    def test_timeout_preserves_verified_progress(self):
        def timeout(w,b):
            w.pos[0]+=12
            return ServiceError("timeout")
        w=World(moves=[timeout])
        r=explore_move(w,w.obs(),{"x":300,"z":0})
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["progress"]["distance_reduced"],12)
        self.assertEqual(r["progress"]["navigation_status"],"progress")
        self.assertEqual(len(w.requests()),1)
        self.assertIn("/status",[p for p,_ in w.calls])

    def test_busy_unknown_outcome_does_not_retry(self):
        def timeout(w,b):
            w.busy="move_to"
            return ServiceError("timeout_unknown_outcome")
        w=World(moves=[timeout])
        r=explore_move(w,w.obs(),{"x":300,"z":0})
        self.assertFalse(r["ok"],r)
        self.assertEqual(r["progress"]["navigation_status"],"unknown")
        self.assertEqual(len(w.requests()),1)

    def test_3d_landmark_requires_height(self):
        w=World(pos=(.5,55,.5),moves=[[.5,55,.5]]*4)
        r=explore_move(w,w.obs(),{"x":0,"y":75,"z":0})
        self.assertFalse(r["progress"]["reached"])
        self.assertEqual(w.requests()[0]["y"],75)
        self.assertIsNotNone(validate_skill_call({"skill":"explore_move","reason":"test",
                                                "args":{"direction":"east","y":75}}))

    def test_alternative_stand_after_path_failure(self):
        w=World(moves=[ServiceError("path_not_found")])
        r=explore_move(w,w.obs(),{"x":10,"z":0})
        self.assertTrue(r["ok"],r)
        self.assertGreaterEqual(r["progress"]["detours"],1)
        self.assertTrue(r["progress"]["reached"])
        self.assertTrue(any(b.get("y")==64 for b in w.requests()[1:]))
        self.assertLessEqual(len(w.requests()),4)

    def test_resume_after_safety_interrupt_and_large_displacement(self):
        w=World()
        r=explore_move(w,w.obs(),{"x":100,"y":64,"z":0},
                       reflex_cb=lambda:[{"kind":"fire_retreat","ok":True}])
        self.assertEqual(r["progress"]["navigation_status"],"interrupted")
        w.pos=[20.5,64,.5]
        self.assertIsNotNone(cache_for(w,w.pos).navigation_goal("overworld"))
        r=explore_move(w,w.obs(),{"direction":"resume"})
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["progress"]["target"],[100.5,64,0.5])
        self.assertFalse(r["progress"]["reached"])
        cache_for(w).reset()
        self.assertIsNone(cache_for(w).navigation_goal())

    def test_rejoin_uses_real_saved_nodes(self):
        w=World()
        route=ensure_shaft(w,[0,90,0],"overworld",surface_entry=True)
        for i in range(1,13):
            note_stair(w,[i-1,91-i,0],[i,90-i,0],(1,0))
        targets=return_targets(w,[8,82,5])
        self.assertTrue(targets)
        self.assertTrue(all(p in route["waypoints"] for p in targets))
        self.assertEqual(targets[-1],[0,90,0])
        self.assertTrue(all(math.dist(a,b)<=6 for a,b in zip(route["waypoints"],route["waypoints"][1:])))

    def test_spatial_view_exposes_recorded_shaft_bearing_without_api_probes(self):
        w = World(pos=(17.5, 72, -9.5))
        ensure_shaft(w, [20, 75, -10], "overworld", surface_entry=True)
        for x, y in ((19, 74), (18, 73), (17, 72)):
            note_stair(w, [x + 1, y + 1, -10], [x, y, -10], (-1, 0))
        before = len(w.calls)
        view = build_spatial_view(w, w.obs(), w.pos, {}, [], probe=False)
        self.assertEqual(len(w.calls), before)
        route = view["shaft_route"]
        self.assertEqual(route["entry_pos"], [20, 75, -10])
        self.assertTrue(route["entry_relative"].startswith("E 2.5m, dy=+3.0"))
        self.assertEqual(route["recorded_ascent_heading"], "east")
        self.assertEqual(route["next_recorded_waypoint"], [18, 73, -10])
        self.assertFalse(route["path_verified_now"])

    def test_spatial_view_without_shaft_does_not_invent_return_route(self):
        w = World(pos=(0.5, 64, 0.5))
        view = build_spatial_view(w, w.obs(), w.pos, {}, [], probe=False)
        self.assertNotIn("shaft_route", view)

    def test_shaft_waypoint_tolerance_is_not_false_ascent_progress(self):
        class Blocked(World):
            def call(self, path, body=None, **kwargs):
                if path == "/move_to":
                    self.calls.append((path, body))
                    raise ServiceError("path_not_found")
                return super().call(path, body, **kwargs)

        w = Blocked(pos=(8.5, 69, .5))
        with (patch("agent_v4.skills_world.return_targets",
                    return_value=[[7, 70, 0], [0, 77, 0]]),
              patch("agent_v4.skills_world._nav_walk",
                    return_value=(w.pos[:], "path_not_found", True, {})),
              patch("agent_v4.skills_world.ascend_staircase",
                    return_value={"ok": False, "error": "need_better_tool", "y_from": 69, "y_to": 69}),
              patch("agent_v4.skills_world._vertical_escape", return_value=None)):
            result = explore_move(w, w.obs(), {"direction": "up", "steps": 8})
        self.assertFalse(result["ok"], result)
        self.assertNotEqual(result["progress"].get("navigation_status"), "progress")
        self.assertEqual(w.pos, [8.5, 69, .5])

    def test_shaft_recovery_reports_verified_displacement(self):
        w = World(pos=(12.5, 65, .5))
        first = True

        def blocked_once(ex, pos, target, *args, **kwargs):
            nonlocal first
            if first:
                first = False
                return pos, "path_not_found", True, {}
            return _nav_walk(ex, pos, target, *args, **kwargs)

        with (patch("agent_v4.skills_world.return_targets",
                    return_value=[[7, 70, 0], [0, 77, 0]]),
              patch("agent_v4.skills_world._nav_walk",
                    side_effect=blocked_once)):
            result = explore_move(w, w.obs(), {"direction": "up", "steps": 8})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"]["navigation_status"], "progress")
        self.assertGreaterEqual(result["progress"]["moved"], .75)

    def test_shaft_return_does_not_claim_downhill_or_away_motion_as_ascent(self):
        # Official steps 49-50 moved sideways / downhill, farther from the
        # saved surface entry, yet used to return ok=True solely for movement.
        for end in ([-28.5,69,-6126.4],[-30.3,70,-6126.5]):
            with self.subTest(end=end):
                w=World(pos=(-29.5,70,-6126.5))
                def partial(ex,pos,target,*args,**kwargs):
                    w.pos=end[:]
                    return w.pos[:],"shaft_waypoint_unreached",True,{}
                with (patch("agent_v4.skills_world.return_targets",
                            return_value=[[-27,71,-6127],[-24,77,-6127]]),
                      patch("agent_v4.skills_world._nav_walk",side_effect=partial)):
                    result=explore_move(w,w.obs(),{"direction":"up","steps":8})
                self.assertFalse(result["ok"],result)
                self.assertEqual(result["progress"]["detail"],
                                 "shaft_return_no_ascent_progress")
                self.assertEqual(result["progress"]["navigation_status"],"blocked")
                self.assertLess(result["progress"]["entry_distance_reduced"],.6)

    def test_shaft_return_accepts_real_horizontal_approach_without_climb(self):
        w=World(pos=(-10.5,70,.5))
        def approach(ex,pos,target,*args,**kwargs):
            w.pos=[-9.5,70,.5]
            return w.pos[:],"shaft_waypoint_unreached",True,{}
        with (patch("agent_v4.skills_world.return_targets",
                    return_value=[[-7,70,0],[-5,70,0]]),
              patch("agent_v4.skills_world._nav_walk",side_effect=approach)):
            result=explore_move(w,w.obs(),{"direction":"up","steps":8})
        self.assertFalse(result["ok"],result)
        self.assertEqual(result["progress"]["detail"],"shaft_return_no_ascent_progress")
        self.assertEqual(result["progress"]["climbed"],0)
        self.assertGreater(result["progress"]["entry_distance_reduced"],.6)

    def test_shaft_entry_arrival_is_not_false_surface_completion(self):
        # Official steps 44 and 60 reached the saved entry but independently
        # observed underground/unknown terrain, not confirmed daylight exit.
        for observed, escaped in (("underground", False), ("unknown", None),
                                  ("surface", True)):
            with self.subTest(observed=observed):
                w=World(pos=(2.5, 64, .5))
                with (patch("agent_v4.skills_world.return_targets",
                            return_value=[[1, 65, 0]]),
                      patch("agent_v4.skills_world.terrain_state",
                            return_value={"state":observed})):
                    result=explore_move(w,w.obs(),{"direction":"up","steps":8})
                self.assertTrue(result["ok"],result)
                self.assertEqual(result["progress"]["shaft_entry_reached"],True)
                self.assertEqual(result["progress"]["surface_reached"],escaped)
                self.assertEqual(result["progress"]["reached"],escaped is True)
                self.assertEqual(result["progress"]["navigation_status"],
                                 "reached" if escaped is True else "progress")

    def test_up_reaching_lower_underground_entry_is_not_ascent(self):
        # Official run 20261128T223755Z steps 92/94: actual Y67 -> Y64,
        # yet saved-entry arrival used to claim successful upward progress.
        for terrain in ("underground","unknown","surface"):
            with self.subTest(terrain=terrain):
                w=World(pos=(-19.5,67,-6117.5))
                with (patch("agent_v4.skills_world.return_targets",
                            return_value=[[-17,64,-6118]]),
                      patch("agent_v4.skills_world.terrain_state",
                            return_value={"state":terrain})):
                    result=explore_move(w,w.obs(),{"direction":"up","steps":12})
                self.assertEqual(w.pos,[-17,64,-6118])
                self.assertEqual(result["progress"]["shaft_entry_reached"],True)
                self.assertEqual(result["progress"]["climbed"],0)
                self.assertEqual(len(w.requests()),1)
                if terrain=="surface":
                    self.assertTrue(result["ok"],result)
                    self.assertTrue(result["progress"]["reached"])
                else:
                    self.assertFalse(result["ok"],result)
                    self.assertEqual(result["progress"]["navigation_status"],"blocked")
                    self.assertEqual(result["progress"]["detail"],
                                     "shaft_return_no_ascent_progress")
                    self.assertGreater(result["progress"]["entry_distance_reduced"],0)
        # A historical surface-entry label is not a live surface observation
        # when the path has in fact descended three blocks.
        w=World(pos=(-19.5,67,-6117.5))
        with (patch("agent_v4.skills_world.return_targets",
                    return_value=[[-17,64,-6118]]),
              patch("agent_v4.skills_world.terrain_state",
                    return_value={"state":"unknown"}),
              patch("agent_v4.skills_world.shaft_for",
                    return_value={"surface_entry":True})):
            result=explore_move(w,w.obs(),{"direction":"up","steps":12})
        self.assertFalse(result["ok"],result)
        self.assertIsNone(result["progress"]["surface_reached"])

    def test_up_can_reach_same_level_shaft_entry_without_climbing(self):
        w=World(pos=(-19.5,64,-6117.5))
        with (patch("agent_v4.skills_world.return_targets",
                    return_value=[[-17,64,-6118]]),
              patch("agent_v4.skills_world.terrain_state",
                    return_value={"state":"underground"})):
            result=explore_move(w,w.obs(),{"direction":"up","steps":8})
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["progress"]["climbed"],0)
        self.assertEqual(result["progress"]["navigation_status"],"progress")

    def test_horizontal_open_requires_known_natural_obstacle(self):
        blocks={(x,y,z):"stone" for x in range(-5,6) for z in range(-5,6) for y in (64,65)}
        w=World(moves=[ServiceError("path_not_found")],blocks=blocks)
        o=w.obs();o["inventory"]={"stone_pickaxe":1}
        r=explore_move(w,o,{"x":10,"z":0})
        # The dug passage is real, but 1m of a 10m trip is not full progress.
        self.assertFalse(r["ok"],r)
        self.assertEqual(r["progress"]["distance_reduced"],1)
        self.assertEqual(r["progress"]["dug_blocks"],2)
        self.assertEqual(r["progress"]["placed_blocks"],0)

    def test_old_home_memory_does_not_block_natural_passage(self):
        blocks={(x,y,z):"stone" for x in range(-5,6) for z in range(-5,6) for y in (64,65)}
        w=World(moves=[ServiceError("path_not_found")],blocks=blocks)
        remember_home(w,new_home(w,[0,64,0],"north","overworld"))
        o=w.obs();o["inventory"]={"stone_pickaxe":1}
        r=explore_move(w,o,{"x":10,"z":0})
        self.assertFalse(r["ok"],r)
        self.assertEqual(r["progress"]["dug_blocks"],2)
        self.assertIn("/dig",[p for p,_ in w.calls])

    def test_staircase_tries_second_candidate(self):
        w=World(moves=[ServiceError("path_not_found")])
        # Four supported one-up cells, no need to place.
        for x,z in ((1,0),(-1,0),(0,1),(0,-1)):
            w.blocks[(x,64,z)]="stone"
        r=ascend_staircase(w,w.pos,65,{"stone_pickaxe":1},cache_for(w),None,max_steps=1)
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["candidate_failures"],1)
        self.assertEqual(r["steps_completed"],1)
        self.assertEqual(len(w.requests()),2)

    def test_vertical_pillar_checks_actual_block_and_position(self):
        w=World()
        o=w.obs();o["inventory"]={"cobblestone":1}
        r=_vertical_escape(_Execution(w,"explore_move",None),o,w.pos)
        self.assertTrue(r["vertical"],r)
        self.assertEqual(w.blocks[(0,64,0)],"cobblestone")
        self.assertGreaterEqual(w.pos[1],65)
        self.assertIn(("/posture",{"jump":True}),w.calls)
        self.assertIn(("/posture",{}),w.calls)
        self.assertFalse(any(b and "wait" in b for _,b in w.calls))

    def test_vertical_pillar_rejects_falling_blocks(self):
        w=World(blocks={(0,67,0):"gravel"})
        o=w.obs();o["inventory"]={"cobblestone":1,"stone_pickaxe":1}
        self.assertIsNone(_vertical_escape(_Execution(w,"explore_move",None),o,w.pos))
        self.assertNotIn("/dig",[p for p,_ in w.calls])
        self.assertNotIn("/control",[p for p,_ in w.calls])

    def test_path_cache_scope_ttl_and_edit_invalidation(self):
        t=[0]
        c=UnreachableCache(clock=lambda:t[0])
        start=[.5,64,.5];target=[10.5,None,.5]
        c.position(start)
        c.mark_path(start,target,"path_not_found")
        self.assertTrue(c.path_blocked(start,target))
        self.assertFalse(c.path_blocked([.5,70,.5],target))
        t[0]=46
        self.assertFalse(c.path_blocked(start,target))
        c.mark_path(start,target,"stalled")
        c.clear_paths()
        self.assertFalse(c.path_blocked(start,target))
        c.mark_path(start,target,"stalled")
        c.position([14,64,0])
        self.assertFalse(c.path_blocked(start,target))

    def test_cached_edge_not_dispatched_again(self):
        # Unknown neighboring cells ensure there are no safe alternate moves.
        class Closed(World):
            def call(self,path,body=None,**kwargs):
                if path=="/get_block":
                    self.calls.append((path,body))
                    return {"result":{"name":None}}
                return super().call(path,body,**kwargs)
        w=Closed(moves=[ServiceError("path_not_found")])
        r=explore_move(w,w.obs(),{"x":10,"z":0})
        self.assertFalse(r["ok"],r)
        self.assertEqual(len(w.requests()),1)
        r=explore_move(w,w.obs(),{"x":10,"z":0})
        self.assertFalse(r["ok"],r)
        self.assertEqual(len(w.requests()),1)
        self.assertEqual(r["progress"]["movement_error"],"cached_path_blocked")

    def test_scan_does_not_clear_real_movement_failures(self):
        failed={"skill":"explore_move","ok":False,"error":"blocked_or_unreachable",
                "progress":{"navigation_status":"blocked"},"checkpoint":{"pos":[.5,64,.5]}}
        scan={"skill":"scan_surroundings","ok":True,"progress":{},
              "checkpoint":{"pos":[.5,64,.5]}}
        self.assertEqual(mobility_state([failed,scan,failed])["state"],"trapped")
        moved={**scan,"checkpoint":{"pos":[8,64,.5]}}
        self.assertNotEqual(mobility_state([failed,scan,failed,moved])["state"],"trapped")
        changed={"skill":"mine_down","ok":True,"progress":{"dug_blocks":2}}
        self.assertNotEqual(mobility_state([failed,failed,changed])["state"],"trapped")

    def test_wait_and_reflex_not_counted_as_obstacles(self):
        waiting={"skill":"explore_move","ok":False,"error":"action_unverified",
                 "progress":{"detail":"wait_for_dawn"}}
        interrupted={"skill":"explore_move","ok":False,"error":"interrupted_by_danger"}
        unknown={"skill":"explore_move","ok":False,"error":"timeout",
                 "progress":{"navigation_status":"unknown"}}
        rows=[waiting,interrupted,unknown,waiting]
        self.assertEqual(mobility_state(rows)["failed_moves"],0)
        self.assertIsNone(detect_stuck_warning(rows))

    def test_idle_status_confirms_progress_after_transport_timeout(self):
        def timed_out(w,b):
            w.pos[0]+=10
            return ServiceError("timeout_unknown_outcome")
        w=World(moves=[timed_out])
        r=explore_move(w,w.obs(),{"x":100,"z":0})
        self.assertTrue(r["ok"],r)
        self.assertEqual(r["progress"]["distance_reduced"],10)
        self.assertFalse(r["progress"]["reached"])
        self.assertEqual(len(w.requests()),1)

    def test_navigation_goal_budget_and_dimension(self):
        w=World()
        c=cache_for(w)
        goal=c.set_navigation([10.5,None,.5],"overworld")
        goal["no_progress_attempts"]=4
        self.assertIsNone(c.navigation_goal("overworld"))
        c.set_navigation([10.5,None,.5],"overworld")
        self.assertIsNone(c.navigation_goal("the_nether"))

    def test_cached_candidates_do_not_consume_recovery_action_budget(self):
        # All direct/detour paths failed previously. They should be skipped
        # without preventing a verified adjacent obstacle from being cleared.
        from agent_v4.skills_world import _nav_candidates
        w=World(blocks={(1,64,0):"stone",(1,65,0):"stone"})
        target=[10.5,None,.5]
        cache=cache_for(w,w.pos)
        cache.mark_path(w.pos,target,"path_not_found")
        for candidate in _nav_candidates(_Execution(w,"explore_move",None),w.pos,target):
            cache.mark_path(w.pos,candidate,"path_not_found")
        o=w.obs();o["inventory"]={"stone_pickaxe":1}
        r=explore_move(w,o,{"x":10,"z":0})
        self.assertFalse(r["ok"],r)
        self.assertEqual(r["progress"]["distance_reduced"],1)
        self.assertEqual(r["progress"]["dug_blocks"],2)
        self.assertEqual(len(w.requests()),1)

    def test_scans_after_wait_do_not_generate_generic_stuck_warning(self):
        waiting={"skill":"explore_move","ok":False,"error":"action_unverified",
                 "progress":{"detail":"wait_for_dawn"},
                 "checkpoint":{"pos":[0,64,0],"items":2,"advancements":1}}
        scan={"skill":"scan_surroundings","ok":True,"progress":{},
              "checkpoint":waiting["checkpoint"]}
        self.assertIsNone(detect_stuck_warning([waiting,scan,waiting,scan,scan,scan]))


class DryRouteTests(unittest.TestCase):
    def test_surface_route_does_not_send_far_water_target(self):
        w=World(blocks={(x,64,z):"water" for x in range(2,12) for z in range(-8,9)})
        raw=w.obs()
        raw["player"]["terrain"]={"state":"surface","source":"verified"}
        r=explore_move(w,raw,{"direction":"east","distance":24})
        self.assertTrue(w.requests(),r)
        self.assertTrue(all(b["x"]<2 for b in w.requests()),w.requests())
        self.assertFalse(r["progress"]["reached"])

    def test_unexpected_water_entry_is_not_navigation_success(self):
        class Wet(World):
            def call(self,path,body=None,*,method="POST"):
                response=super().call(path,body,method=method)
                if path=="/status" and self.requests():
                    response["result"].update(in_water=True,submerged=False)
                return response
        from .reachability import cache_for
        w=Wet()
        r=explore_move(w,w.obs(),{"direction":"east","distance":5})
        self.assertFalse(r["ok"],r)
        self.assertEqual(r["progress"]["navigation_status"],"water_entered")
        self.assertFalse(r["progress"]["reached"])
        self.assertTrue(cache_for(w).water_active)
