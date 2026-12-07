"""Regression for the official step 28/29 discovered-ore information loss."""
import json
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch
from agent_v4.obs_builder import build_compact_state, _recent_steps
from agent_v4.world_memory import note_step, nearby_ore_sightings


class OreObservationTests(unittest.TestCase):
    def setUp(self):
        self.mc = SimpleNamespace()
        self.ores = {'iron_ore': [[173, 34, -6393], [174, 33, -6394]]}
        self.result = {'ok': True, 'progress': {'steps_completed': 1, 'gained': {}, 'discovered_ores': self.ores}}
        self.decision = {'skill': 'mine_down', 'args': {'target_y': 16, 'steps': 10}}
        self.recent = [{**self.decision, **self.result}]
        self.raw = {'player': {'pos': [172.5, 38, -6394.6], 'dimension': 'overworld', 'health': 20, 'food': 20, 'time_of_day': 1000}, 'inventory': {'stone_pickaxe': 1, 'crafting_table': 1, 'cobblestone': 100, 'birch_planks': 1, 'stick': 2}, 'visible_blocks': [{'name': 'stone', 'pos': [169, 38, -6394]}]}

    def test_real_failure_shape_reaches_next_model_observation(self):
        note_step(self.mc, 'overworld', self.decision, self.result)
        cs = build_compact_state(self.mc, self.raw, self.recent, {}, [], None, 29, v5_mode=True)
        self.assertEqual(cs['nearby']['discovered_ores'], self.ores)
        self.assertNotIn('iron_ore', cs['nearby']['blocks'])
        self.assertEqual(cs['recent_steps'][-1]['progress']['discovered_ores'], self.ores)
        self.assertEqual(cs['progression_guide']['next'], 'gather_block(iron_ore,count=3)')
        self.assertLessEqual(len(json.dumps(cs, ensure_ascii=False)), 3500)

    def test_history_survives_crafting_but_not_dimension_distance_or_expiry(self):
        t = datetime.now(timezone.utc)
        with patch('agent_v4.world_memory._now', return_value=t):
            note_step(self.mc, 'overworld', self.decision, self.result)
            note_step(self.mc, 'overworld', {'skill': 'craft_chain'}, {'ok': True})
            self.assertEqual(nearby_ore_sightings(self.mc, 'overworld', [172,38,-6394], []), self.ores)
            self.assertFalse(nearby_ore_sightings(self.mc, 'the_nether', [172,38,-6394], []))
            self.assertFalse(nearby_ore_sightings(self.mc, 'overworld', [0,38,0], []))
            self.assertEqual(nearby_ore_sightings(self.mc, 'overworld', [172,38,-6394], [{'name':'air','pos':[173,34,-6393]}]), {'iron_ore': [[174,33,-6394]]})
        with patch('agent_v4.world_memory._now', return_value=t+timedelta(minutes=6)):
            self.assertFalse(nearby_ore_sightings(self.mc, 'overworld', [172,38,-6394], []))

    def test_first_compaction_preserves_discovery(self):
        self.assertEqual(_recent_steps(self.recent, full_progress=True)[0]['progress']['discovered_ores'], self.ores)

    def test_real_direction_and_diamond_tool_requirement(self):
        self.raw["player"]["pos"] = [193.5, 6, -6325.4]
        self.raw["visible_blocks"] = [{"name": "iron_ore", "pos": [198, 6, -6339]},
                                     {"name": "deepslate_diamond_ore", "pos": [195, 4, -6325]}]
        cs = build_compact_state(self.mc, self.raw, [], {}, [], None, 76, v5_mode=True)
        rel = cs["nearby"]["ore_rel"]
        self.assertEqual(rel["iron_ore"]["dir"], "N")
        self.assertEqual(rel["iron_ore"]["dist"], 14.3)
        self.assertFalse(rel["deepslate_diamond_ore"]["tool_ok"])
        self.raw["inventory"]["iron_pickaxe"] = 1
        cs = build_compact_state(self.mc, self.raw, [], {}, [], None, 77, v5_mode=True)
        self.assertTrue(cs["nearby"]["ore_rel"]["deepslate_diamond_ore"]["tool_ok"])
        self.assertLessEqual(len(json.dumps(cs, ensure_ascii=False)), 3500)

    def test_remaining_ore_after_single_dig_or_gather_reaches_next_turn(self):
        from agent_v4.policy_v5 import _format_feedback
        for skill in ("interact_world", "gather_block"):
            mc = SimpleNamespace()
            result = {"ok": True, "progress": {"gained": {"raw_iron": 1}, "discovered_ores": self.ores}}
            note_step(mc, "overworld", {"skill": skill}, result)
            cs = build_compact_state(mc, self.raw, [], {}, [], None, 77, v5_mode=True)
            self.assertEqual(cs["nearby"]["discovered_ores"], self.ores)
            self.assertTrue(cs["nearby"]["ore_rel"]["iron_ore"]["historical"])
            self.assertIn("discovered_ores", _format_feedback({"skill":skill}, result))
            self.assertLessEqual(len(json.dumps(cs, ensure_ascii=False)),3500)

    def test_all_common_ores_and_remaining_tool_uses(self):
        from agent_v4.resource_runtime import _ORES, _RAW_ORE_SOURCES
        for base in ("iron", "diamond", "gold", "redstone", "lapis", "emerald", "copper", "coal"):
            self.assertIn(base+"_ore", _ORES)
            self.assertIn("deepslate_"+base+"_ore", _ORES)
            self.assertIn("deepslate_"+base+"_ore", _RAW_ORE_SOURCES[base+"_ore"])
        self.raw["inventory"] = [{"name":"iron_pickaxe","count":1,"durability_used":244},
                                 {"name":"stone_pickaxe","count":1,"durability_used":12}]
        self.raw["visible_blocks"] = [{"name":"deepslate_gold_ore","pos":[173,38,-6394]},
                                     {"name":"deepslate_redstone_ore","pos":[174,38,-6394]},
                                     {"name":"deepslate_lapis_ore","pos":[175,38,-6394]}]
        cs = build_compact_state(self.mc,self.raw,[],{},[],None,1,v5_mode=True)
        self.assertEqual(cs["pickaxe_uses_left"], {"iron_pickaxe":6,"stone_pickaxe":119})
        for block in self.raw["visible_blocks"]:
            self.assertTrue(cs["nearby"]["ore_rel"][block["name"]]["tool_ok"])
        self.assertIn("nearly worn out",cs["progression_guide"]["tool_note"])
        self.raw["inventory"] = [{"name":"stone_pickaxe","count":1,"durability_used":12}]
        cs = build_compact_state(self.mc,self.raw,[],{},[],None,2,v5_mode=True)
        self.assertFalse(cs["nearby"]["ore_rel"]["deepslate_gold_ore"]["tool_ok"])
        self.assertFalse(cs["nearby"]["ore_rel"]["deepslate_redstone_ore"]["tool_ok"])
        self.assertTrue(cs["nearby"]["ore_rel"]["deepslate_lapis_ore"]["tool_ok"])
        self.assertIn("No iron-tier pick",cs["progression_guide"]["tool_note"])
        self.assertLessEqual(len(json.dumps(cs, ensure_ascii=False)),3500)
