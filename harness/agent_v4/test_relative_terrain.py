"""Height-independent terrain and escape regressions; no live API calls."""
import unittest
from unittest.mock import patch

from agent_v4.terrain import terrain_state, mobility_state, surface_reached, shore_height
from agent_v4.survival_guide import guide
from agent_v4.skills_world import explore_move
from agent_v4.staircase import ascend_staircase
from agent_v4.reachability import cache_for
from agent_v4.shaft_route import ensure_shaft, note_stair, return_targets
from agent_v4.runner import AgentV4Runner


class LocalTerrain:
    def __init__(self, roof="air", floor="grass_block"):
        self.roof, self.floor = roof, floor
        self.calls = []

    def call(self, path, body=None, **kwargs):
        self.calls.append((path, body))
        assert path == "/get_block"
        return {"result": {"name": self.floor if body["pos"][1] == 54 else self.roof}}


def raw(y, **kw):
    return {"player": {"pos": [0.5,y,0.5], "dimension": "overworld", **kw}}


class TerrainTests(unittest.TestCase):
    def test_low_surface_is_not_underground(self):
        mc = LocalTerrain()
        state = terrain_state(mc, raw(55), probe=True)
        self.assertEqual(state["state"], "surface")
        self.assertEqual(len(mc.calls), 4)
        self.assertEqual(guide(raw(55, terrain=state)["player"], {}, ["bed"])["current_stage"], "initial_resources")

    def test_high_cave_returns_to_surface(self):
        mc = LocalTerrain(roof="stone", floor="stone")
        state = terrain_state(mc, raw(85), probe=True)
        self.assertEqual(state["state"], "underground")
        self.assertEqual(guide(raw(85, terrain=state)["player"], {}, ["bed"])["current_stage"], "initial_resources")

    def test_missing_read_is_not_air_even_with_nearby_tree(self):
        mc = LocalTerrain(roof=None)
        observation = raw(85)
        observation["visible_blocks"] = [{"name":"oak_log","pos":[2,85,0]}]
        self.assertEqual(terrain_state(mc, observation, probe=True)["state"], "unknown")
        self.assertLessEqual(len(mc.calls), 4)

    def test_surface_anchor_expiration_and_death(self):
        mc = LocalTerrain()
        self.assertEqual(terrain_state(mc, raw(55), probe=True)["state"], "surface")
        far = {"player": {"pos":[100,55,0],"dimension":"overworld"}}
        mc.roof = None
        self.assertNotIn("last_surface_pos", terrain_state(mc, far, probe=True))
        mc.roof = "air"
        terrain_state(mc, raw(55), probe=True)
        AgentV4Runner(mc, object(), None)._invalidate()
        self.assertFalse(hasattr(mc,"_agent_v4_surface_anchor"))

    def test_verified_high_shaft_return(self):
        mc = LocalTerrain()
        ensure_shaft(mc,[0,90,0],"overworld",surface_entry=True)
        note_stair(mc,[0,90,0],[4,86,0],(1,0))
        down = {"player":{"pos":[4,86,0],"dimension":"overworld"}}
        self.assertEqual(terrain_state(mc, down, probe=True)["state"],"underground")
        self.assertEqual(terrain_state(mc,raw(90),probe=True)["state"],"surface")
        self.assertFalse(mc.calls)

    def test_high_cave_open_headroom_is_not_proof_of_surface(self):
        mc = LocalTerrain(roof="air",floor="stone")
        t=terrain_state(mc,raw(90),probe=True)
        self.assertEqual(t["state"],"unknown")
        self.assertIsNone(surface_reached(t))
        self.assertTrue(shore_height([0,90,0],[2,91,0]))
        self.assertTrue(shore_height([0,40,0],[2,41,0]))

    def test_stepwise_route_midpoint_and_unverified_entry(self):
        mc=LocalTerrain(roof="air",floor="stone")
        ensure_shaft(mc,[0,100,0],"overworld",surface_entry=True)
        for i in range(1,15):
            note_stair(mc,[i-1,101-i,0],[i,100-i,0],(1,0))
        self.assertEqual(terrain_state(mc,{"player":{"pos":[7.5,93,.5],"dimension":"overworld"}},probe=True)["state"],"underground")
        self.assertEqual(return_targets(mc,[7.5,93,.5]),
                         [[i,100-i,0] for i in range(6,-1,-1)])
        other=LocalTerrain(roof="air",floor="stone")
        ensure_shaft(other,[0,90,0],"overworld")
        note_stair(other,[0,90,0],[1,89,0],(1,0))
        self.assertNotEqual(terrain_state(other,raw(90),probe=True)["state"],"surface")

    def test_existing_validated_home_is_surface_even_under_roof(self):
        from agent_v4.home_memory import new_home, remember_home
        mc=LocalTerrain(roof="stone",floor="stone")
        home=new_home(mc,[0,85,0],"north","overworld")
        home["home_complete"]=True
        remember_home(mc,home)
        self.assertEqual(terrain_state(mc,raw(85),probe=True)["state"],"surface")

    def test_canopy_side_column_is_bounded(self):
        class Forest(LocalTerrain):
            def call(self,path,body=None,**kw):
                self.calls.append((path,body))
                x,y,z=body["pos"]
                name="grass_block" if y==84 else "jungle_log" if x==0 and z==0 and y==88 else "air"
                return {"result":{"name":name}}
        mc=Forest()
        t=terrain_state(mc,raw(85),probe=True,step=1)
        self.assertEqual(t["state"],"surface")
        self.assertEqual(t["source"],"local_columns")
        self.assertLessEqual(len(mc.calls),8)

    def test_continuity_expires_and_never_refreshes_anchor(self):
        mc=LocalTerrain()
        t=terrain_state(mc,raw(55),probe=True,step=0)
        self.assertEqual(t["source"],"local_blocks")
        mc.roof=mc.floor=None
        for i in range(1,6):
            observation={"player":{"pos":[i+.5,55,.5],"dimension":"overworld"}}
            t=terrain_state(mc,observation,probe=True,step=i)
            self.assertEqual(t["source"],"continuity")
            self.assertEqual(t["evidence_age_steps"],i)
            self.assertIsNone(surface_reached(t))
            self.assertEqual(t["last_surface_pos"],[.5,55,.5])
        self.assertEqual(terrain_state(mc,raw(55),probe=True,step=6)["state"],"unknown")

    def test_continuity_is_invalidated_by_downward_mining_water_and_dimension(self):
        for action in ("mine","water","dimension"):
            with self.subTest(action=action):
                mc=LocalTerrain()
                terrain_state(mc,raw(55),probe=True,step=0)
                mc.roof=mc.floor=None
                p=raw(55,in_water=action=="water")
                if action=="dimension":
                    p["player"]["dimension"]="the_nether"
                t=terrain_state(mc,p,probe=True,step=1,recent_steps=[
                    {"skill":"mine_down","ok":True}] if action=="mine" else [])
                self.assertEqual(t["state"],"unknown")
                self.assertFalse(hasattr(mc,"_agent_v4_terrain_evidence"))

    def test_open_cave_without_surface_evidence_is_unknown_and_bounded(self):
        class Cave(LocalTerrain):
            def call(self,path,body=None,**kw):
                self.calls.append((path,body))
                if path=="/find_blocks":
                    return {"result":{"blocks":[]}}
                return {"result":{"name":"stone" if body["pos"][1]==84 else "air"}}
        mc=Cave()
        t=terrain_state(mc,raw(85),probe=True,step=0)
        self.assertEqual(t["state"],"unknown")
        self.assertEqual(t["evidence"]["roof"],["air"]*3)
        self.assertEqual(sum(p=="/find_blocks" for p,_ in mc.calls),1)
        terrain_state(mc,raw(85),probe=True,step=1)
        self.assertEqual(sum(p=="/find_blocks" for p,_ in mc.calls),1)

    def test_escape_retains_active_shallow_task(self):
        p=raw(85,terrain={"state":"surface"},mobility={"state":"trapped"})["player"]
        task={"target":"stone_pickaxe"}
        g=guide(p,{"wooden_pickaxe":1},["bed"],previous="stone_tools",previous_task=task)
        self.assertEqual(g["current_stage"],"escape_terrain")
        self.assertEqual(g["resume_task"],"stone_pickaxe")

    def test_mobility_independent_of_terrain_and_reset_after_success(self):
        failed={"skill":"explore_move","ok":False,"error":"blocked_or_unreachable",
                "checkpoint":{"pos":[0,85,0]}}
        mobility=mobility_state([failed,failed])
        self.assertEqual(mobility["state"],"trapped")
        player=raw(85, terrain={"state":"surface"}, mobility=mobility)["player"]
        self.assertEqual(guide(player,{},["bed"])["current_stage"],"escape_terrain")
        self.assertEqual(mobility_state([failed,{"skill":"explore_move","ok":True,
            "progress":{"climbed":1}}])["state"],"free")
        self.assertNotEqual(mobility_state([{"skill":"craft_chain","ok":False}]*3)["state"],"trapped")

    def test_high_altitude_up_reuses_existing_staircase(self):
        class World:
            def call(self, path, body=None, **kwargs):
                if path == "/move_to":
                    return {"ok":False,"error":{"code":"path_not_found"}}
                return {"result":{"pos":[.5,85,.5]}}
        with patch("agent_v4.skills_world.ascend_staircase",return_value={
                "ok":True,"steps_completed":1,"error":None}) as climb:
            result=explore_move(World(),raw(85,terrain={"state":"surface"}),
                                {"direction":"up","steps":12})
        self.assertTrue(result["ok"],result)
        self.assertEqual(climb.call_args.args[2],91)
        self.assertEqual(climb.call_args.kwargs["max_steps"],8)

    def test_staircase_builds_support_without_pick_and_verifies(self):
        class World:
            def __init__(self, floor):
                self.floor = floor
                self.blocks = {}
                self.calls=[]
            def call(self,path,body=None,**kw):
                self.calls.append((path,body))
                if path == "/get_block":
                    point = tuple(body["pos"])
                    return {"result":{"name":self.blocks.get(point,self.floor if point[1]==84 else "air")}}
                if path == "/place":
                    self.blocks[(body["x"],body["y"],body["z"])]=body["item"]
                    return {"result":{"placed":body["item"]}}
                if path == "/move_to":
                    return {"result":{"pos":[body["x"]+.5,body["y"],body["z"]+.5]}}
                raise AssertionError(path)
        mc=World("stone")
        result=ascend_staircase(mc,[.5,85,.5],86,{"cobblestone":1},cache_for(mc),None,max_steps=1)
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["placed_blocks"],1)
        self.assertEqual(result["y_to"],86)
        for floor in ("air","water",None):
            mc=World(floor)
            result=ascend_staircase(mc,[.5,85,.5],86,{"cobblestone":1},cache_for(mc),None,max_steps=1)
            self.assertFalse(result["ok"],result)
            self.assertNotIn("/place",[p for p,_ in mc.calls])

if __name__ == "__main__":
    unittest.main()
