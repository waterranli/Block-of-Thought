"""Local-only closure and crafting regressions; no official API connections."""
import unittest
from unittest.mock import patch

from shared.core import Minecraft
from .test_b3_skills_resource import FakeMC, RECIPES
from .shelter import emergency_space
from .skills_resource import craft_chain


class NightCraftWorld(FakeMC):
    cached_block_name=Minecraft.cached_block_name
    remember_block_name=Minecraft.remember_block_name
    invalidate_block_cache=Minecraft.invalidate_block_cache
    _extract_block_key=staticmethod(Minecraft._extract_block_key)

    def __init__(self, stock):
        super().__init__(stock, get_blocks={(0,62,0):"air",(0,63,0):"air",
                                         (0,64,0):"dirt"})
        self.pos=[.5,62,.5]
        self._block_cache={}
        self.block_cache_ttl=15.0
        self._agent_v4_emergency_shelter={"pos":[0,65,0],"surface_y":65,
            "sealed":True,"dimension":"overworld","cells":[[0,62,0]],"partial":[]}

    def call(self, endpoint, body=None, *, method="POST"):
        response=super().call(endpoint,body,method=method)
        if endpoint=="/get_block":
            self.remember_block_name(body["pos"],response["result"]["name"])
        if endpoint in ("/dig","/place"):
            self.invalidate_block_cache((body or {}).get("pos"))
        return response

    def observation(self):
        return {"player":{"pos":self.pos[:],"dimension":"overworld",
                          "time_of_day":16000},"inventory":self.stock.copy()}


class NightCraftTests(unittest.TestCase):
    def test_boundary_cache_reused_and_write_reveals_real_breach(self):
        world=NightCraftWorld({"stone_pickaxe":1})
        player=world.observation()["player"]
        self.assertTrue(emergency_space(world,player)["sealed"])
        first=sum(p=="/get_block" for p,_,_ in world.calls)
        self.assertGreater(first,5)
        self.assertTrue(emergency_space(world,player)["sealed"])
        self.assertEqual(sum(p=="/get_block" for p,_,_ in world.calls),first)
        world.call("/dig",{"pos":[0,64,0],"collect":True})
        reopened=emergency_space(world,player)
        self.assertFalse(reopened["sealed"])
        self.assertEqual(reopened["breach_pos"],[0,64,0])
        self.assertEqual(reopened["breach_block"],"air")

    def test_unknown_boundary_is_not_reported_as_a_real_hole(self):
        world=NightCraftWorld({})
        world.get_blocks[(0,64,0)]=None
        room=emergency_space(world,world.observation()["player"])
        self.assertFalse(room["sealed"])
        self.assertNotIn("breach_pos",room)

    def test_two_by_two_recipes_never_check_shelter_station(self):
        recipes=[("oak_planks",{"oak_log":1}),
                 ("stick",{"oak_planks":2}),
                 ("crafting_table",{"oak_planks":4}),
                 ("torch",{"coal":1,"stick":1})]
        with patch.dict(RECIPES,{"torch":({"coal":1,"stick":1},4,False)}):
            for item,stock in recipes:
                with self.subTest(item=item):
                    world=NightCraftWorld(stock)
                    world.get_blocks[(0,64,0)]="air"  # Genuine breach.
                    result=craft_chain(world,world.observation(),{"item":item,"count":1})
                    self.assertTrue(result["ok"],result)
                    self.assertNotIn("/get_block",[p for p,_,_ in world.calls])
                    self.assertNotIn("/place",[p for p,_,_ in world.calls])

    def test_table_recipe_is_not_blocked_by_v4_night_hijack(self):
        world=NightCraftWorld({"oak_planks":3,"stick":2,"crafting_table":1})
        world.get_blocks[(0,64,0)]="air"
        room=emergency_space(world,world.observation()["player"])
        self.assertFalse(room["sealed"])
        self.assertEqual(room["breach_pos"],[0,64,0])
        self.assertEqual(room["breach_block"],"air")
        result=craft_chain(world,world.observation(),{"item":"wooden_pickaxe","count":1})
        self.assertNotEqual((result.get("progress") or {}).get("detail"),"night_boundary_unverified")
