"""Shared physical-operation contracts; no external Minecraft server."""
import unittest

from .test_navigation import CachedWorld
from .test_v5_1_terrain_agency import TerrainMC
from .skills_world import _Execution
from .world_ops import (best_tool, dangerous_material, live_inventory,
                        pick_filler, pos3, read_block, verified_dig,
                        verified_place)


class SharedWorldOpsTests(unittest.TestCase):
    def test_read_block_cache_hit_and_fresh_postwrite_query(self):
        world=CachedWorld(blocks={(1,64,0):"stone"})
        self.assertEqual(read_block(world,(1,64,0)),"stone")
        self.assertEqual(read_block(world,(1,64,0)),"stone")
        self.assertEqual(sum(p=="/get_block" for p,_ in world.calls),1)
        world.blocks[1,64,0]="air"
        self.assertEqual(read_block(world,(1,64,0),refresh=True),"air")
        self.assertEqual(sum(p=="/get_block" for p,_ in world.calls),2)

    def test_inventory_envelopes_match_guarded_execution(self):
        world=TerrainMC(stock={"stone_pickaxe":1,"cobblestone":3})
        direct=live_inventory(world)
        wrapped=_Execution(world,"interact_world",None)
        self.assertEqual(live_inventory(wrapped),direct)
        self.assertEqual(wrapped.calls,1)

    def test_tool_and_filler_order_and_hazards(self):
        stock={"stone_pickaxe":1,"wooden_axe":1,"dirt":4}
        self.assertEqual(best_tool(stock,"iron_ore"),"stone_pickaxe")
        self.assertIsNone(best_tool(stock,"diamond_ore"))
        self.assertEqual(best_tool(stock,"birch_log"),"wooden_axe")
        self.assertEqual(pick_filler(stock),"dirt")
        self.assertTrue(dangerous_material("lava"))
        self.assertTrue(dangerous_material(None))
        self.assertFalse(dangerous_material("stone"))
        self.assertTrue(pos3([.5,64,0]))
        self.assertFalse(pos3([True,64,0]))

    def test_verified_edits_reread_exact_world_state(self):
        world=TerrainMC(stock={"dirt":6,"stone_pickaxe":1})
        ex=_Execution(world,"interact_world",None)
        target=(1,64,0)
        self.assertEqual(verified_dig(ex,target,{"stone_pickaxe":1}),"dirt")
        self.assertEqual(world.name(target),"air")
        self.assertEqual(verified_place(ex,target,"dirt"),"dirt")
        self.assertEqual(world.name(target),"dirt")

    def test_conserve_high_tier_tools_and_all_ore_drops(self):
        from .world_ops import ORE_DROPS
        from .mining import DROPS
        stock = {"stone_pickaxe":1,"iron_pickaxe":1,"diamond_pickaxe":1}
        for block in ("stone","deepslate","iron_ore","deepslate_copper_ore","lapis_ore"):
            self.assertEqual(best_tool(stock,block,conserve=True),"stone_pickaxe")
        for block in ("diamond_ore","deepslate_gold_ore","redstone_ore","emerald_ore"):
            self.assertEqual(best_tool(stock,block,conserve=True),"iron_pickaxe")
            self.assertIsNone(best_tool({"stone_pickaxe":1},block,conserve=True))
        self.assertEqual(DROPS,ORE_DROPS)
        self.assertEqual(DROPS["deepslate_gold_ore"],"raw_gold")
        self.assertEqual(DROPS["nether_gold_ore"],"gold_nugget")
        self.assertEqual(best_tool({"stone_pickaxe":1},"nether_gold_ore"),"stone_pickaxe")

    def test_direct_dig_will_not_destroy_diamond_with_stone_pick(self):
        from .skills_world import interact_world
        world=TerrainMC(stock={"stone_pickaxe":1})
        target=[1,64,0]
        original=world.call
        calls=[]
        def call(path,body=None,method="POST"):
            calls.append(path)
            if path=="/get_block" and body.get("pos")==target:
                return {"ok":True,"result":{"name":"deepslate_diamond_ore"}}
            return original(path,body,method=method)
        world.call=call
        result=interact_world(world,{"player":{"pos":[.5,64,.5],"health":20},"inventory":{"stone_pickaxe":1}}, {"action":"dig","pos":target})
        self.assertFalse(result["ok"],result)
        self.assertNotIn("/dig",calls)
        self.assertEqual(result["progress"].get("detail"),"missing_tool_or_undiggable")
