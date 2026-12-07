"""V5.2 world-fact persistence tests; no official-server operations."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_v4.world_memory import (
    compact_summary, note_step, on_death, record_observation)


class Client:
    pass


class WorldMemoryTests(unittest.TestCase):
    def test_restart_retains_observations_without_claiming_live_route(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "account.json"
            mc = Client()
            mc._agent_v4_world_memory_file = path
            shaft = {"entry_pos": [10, 70, 10], "deepest_pos": [18, 62, 10],
                     "dimension": "overworld", "verification": "verified",
                     "last_verified_at": "2026-11-29T18:00:00+00:00"}
            record_observation(mc, "overworld", [
                {"name": "iron_ore", "pos": [13, 59, 10]},
                {"name": "stone", "pos": [1, 1, 1]}], shaft)
            self.assertTrue(path.exists())
            fresh = Client()
            fresh._agent_v4_world_memory_file = path
            mem = compact_summary(fresh, "overworld", [12, 63, 10])
            self.assertEqual(mem["landmarks"][0]["name"], "iron_ore")
            self.assertEqual(mem["landmarks"][0]["source"], "visible_blocks")
            self.assertIsNone(mem["landmarks"][0]["last_verified_at"])
            self.assertEqual(mem["main_shaft"]["verification"], "needs_recheck")
            self.assertAlmostEqual(mem["main_shaft"]["entry_distance"], 7.3, places=1)

    def test_world_dimension_and_account_records_are_isolated(self):
        with TemporaryDirectory() as folder:
            first, other = Client(), Client()
            first._agent_v4_world_memory_file = Path(folder) / "account_a.json"
            other._agent_v4_world_memory_file = Path(folder) / "account_b.json"
            record_observation(first, "overworld", [
                {"name": "diamond_ore", "pos": [1, -40, 1]}])
            record_observation(first, "the_nether", [
                {"name": "nether_gold_ore", "pos": [10, 50, 3]}])
            self.assertEqual(compact_summary(first, "overworld", [1, -40, 1])
                             ["landmarks"][0]["name"], "diamond_ore")
            self.assertEqual(compact_summary(first, "the_nether", [10, 50, 3])
                             ["landmarks"][0]["name"], "nether_gold_ore")
            self.assertEqual(compact_summary(other, "overworld", [1, -40, 1])
                             ["landmarks"], [])

    def test_partial_work_is_only_a_hint_and_death_preserves_world_facts(self):
        mc = Client()
        record_observation(mc, "overworld", [
            {"name": "oak_log", "pos": [16, 73, 5]}])
        decision = {"skill": "gather_block",
                    "args": {"block_types": ["oak_log"]}}
        progress = {"status": "partial", "partial": True,
                    "target_pos": [16, 73, 5],
                    "target_block": "oak_log",
                    "remaining_distance": 5.3,
                    "distance_reduced": 1.1}
        note_step(mc, "overworld", decision,
                  {"ok": True, "progress": progress})
        note_step(mc, "overworld", decision,
                  {"ok": True, "progress": progress})
        task = compact_summary(mc, "overworld", [10, 73, 5])["working_task"]
        self.assertEqual(task["attempts"], 2)
        self.assertEqual(task["remaining_distance"], 5.3)
        self.assertEqual(task["source"], "verified_status_position")
        on_death(mc)
        mem = compact_summary(mc, "overworld", [10, 73, 5])
        self.assertIsNone(mem["working_task"])
        self.assertEqual(mem["landmarks"][0]["name"], "oak_log")

    def test_reposition_scan_and_tool_preparation_preserve_unfinished_work(self):
        mc = Client()
        note_step(mc, "overworld", {"skill": "gather_block"},
                  {"ok": True, "progress": {
                      "partial": True, "target_pos": [6, 65, 1],
                      "remaining_distance": 4, "distance_reduced": 1}})
        choice = {"skill": "explore_move", "args": {"direction": "west"}}
        note_step(mc, "overworld", choice, {"ok": True, "progress": {}})
        note_step(mc, "overworld", {"skill": "scan_surroundings"}, {"ok": True})
        note_step(mc, "overworld", {"skill": "craft_chain",
                                    "args": {"item": "wooden_pickaxe"}}, {"ok": True})
        self.assertEqual(choice["args"], {"direction": "west"})
        self.assertEqual(compact_summary(mc, "overworld", None)["working_task"]
                         ["target_pos"], [6, 65, 1])
        note_step(mc, "overworld", {"skill": "gather_block"},
                  {"ok": True, "progress": {"gained": {"oak_log": 2}}})
        self.assertIsNone(compact_summary(mc, "overworld", None)["working_task"])

    def test_explicit_goal_completion_clears_prior_partial_even_if_flag_stale(self):
        mc = Client()
        note_step(mc, "overworld", {"skill": "gather_block"},
                  {"ok": True, "progress": {
                      "partial": True, "target_pos": [6, 65, 1],
                      "remaining_distance": 3.5, "distance_reduced": 1,
                      "remaining_count": 2}})
        self.assertEqual(compact_summary(mc, "overworld", None)["working_task"]
                         ["remaining_count"], 2)
        note_step(mc, "overworld", {"skill": "gather_block"},
                  {"ok": True, "progress": {
                      "partial": True, "goal_met": True,
                      "target_pos": [6, 65, 1]}})
        self.assertIsNone(compact_summary(mc, "overworld", None)["working_task"])

    def test_broken_json_does_not_poison_memory(self):
        with TemporaryDirectory() as folder:
            mc = Client()
            path = Path(folder) / "memory.json"
            path.write_text("{bad json", encoding="utf-8")
            mc._agent_v4_world_memory_file = path
            mem = compact_summary(mc, "overworld", [0, 64, 0])
            self.assertEqual(mem["landmarks"], [])
            record_observation(mc, "overworld", [
                {"name": "coal_ore", "pos": [1, 45, 1]}])
            self.assertEqual(json.loads(path.read_text())["schema_version"], 1)


if __name__ == "__main__":
    unittest.main()
