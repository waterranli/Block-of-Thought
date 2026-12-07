"""B4 offline gates: death transition, expired corpse, bad API, and recorder."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

from agent_v4.runner import (
    AgentV4Runner, DeathAwareTeacherPolicy, _valid_recovery, normalize_last_death,
    assess_gate)
from agent_v4.recorder import DistillRecorder
from agent_v4.schema import validate_skill_result
try:
    from shared.core import ServiceError
except ImportError:
    from harness.shared.core import ServiceError


class FakeMC:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.index = 0
        self.calls = []
        self._agent_v4_adv_cache = {"inventory": (), "completed": {"old:id"}}

    def call(self, path, body=None, *, method="POST"):
        self.calls.append((path, body, method))
        if path == "/status":
            value = self.statuses[min(self.index, len(self.statuses)-1)]
            self.index += 1
            if isinstance(value, Exception):
                raise value
            return {"ok": True, "result": value}
        if path == "/advancements":
            return {"ok": True, "result": {"advancements": []}}
        if path == "/inventory":
            return {"ok": True, "result": {"items": []}}
        if path == "/get_entities":
            return {"ok": True, "result": {"entities": []}}
        return {"ok": True, "result": {}}

    def observe(self, **kwargs):
        return {"player": self.call("/status", method="GET")["result"],
                "inventory": [], "nearby_entities": [], "visible_blocks": [],
                "recent_events": [], "_last_seq": 0}


class FakePolicy:
    last_raw_model_output = '{"skill":"scan_surroundings"}'
    prompt_version = "b4-test"
    def decide(self, compact):
        return {"reason": "scan", "skill": "scan_surroundings",
                "args": {"block_types": ["oak_log"], "radius": 16}}


class B4Tests(unittest.TestCase):
    def make_runner(self, mc, *, poll=0):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        return AgentV4Runner(mc, FakePolicy(),
            DistillRecorder("b4test", self.temp.name), poll_s=poll,
            ready_timeout_s=.02)

    def test_status_dead_not_ready_then_respawn_no_relogin(self):
        death = {"pos": [6, 64, 2], "dropped_items_at": [6, 64, 2],
                 "t": int(time.time()*1000)}
        mc = FakeMC([
            {"ready": False, "readiness_state": "dead", "death_count": 0},
            {"ready": False, "readiness_state": "loading_world", "death_count": 0},
            {"ready": True, "alive": True, "death_count": 1,
             "last_death": death}])
        runner = self.make_runner(mc)
        runner.scan_memory = {"found": {"oak_log": [[1, 2, 3]]}}
        runner.recent_steps = [{"skill": "combat_engage", "args": {"entity_id": 12}}]
        self.assertTrue(runner.wait_ready())
        self.assertEqual(runner.death_count, 1)
        self.assertEqual(runner.scan_memory, {})
        self.assertEqual(runner.recent_steps, [])
        self.assertFalse(hasattr(mc, "_agent_v4_adv_cache"))
        self.assertNotIn("/auth/login", [c[0] for c in mc.calls])
        state = runner.compact({"player": {"pos": [0, 64, 0],
                                           "dimension": "overworld"}, "inventory": []})
        self.assertEqual(state["last_death"]["dropped_items_at"], [6, 64, 2])

    def test_duplicate_status_does_not_double_count(self):
        death = {"pos": [1, 2, 3], "t": int(time.time()*1000)}
        status = {"alive": True, "ready": True, "death_count": 1, "last_death": death}
        runner = self.make_runner(FakeMC([status]))
        runner.status()
        runner.status()
        # The first status is a baseline even if it includes an old death.
        self.assertEqual(runner.death_count, 0)

    def test_prior_deaths_are_baselined_and_only_new_increments_count(self):
        old = {"pos": [1, 2, 3], "t": 1000}
        fresh = {"pos": [4, 5, 6], "t": 2000}
        mc = FakeMC([{"alive": True, "death_count": 19, "last_death": old},
                     {"alive": True, "death_count": 19, "last_death": old},
                     {"alive": True, "death_count": 20, "last_death": fresh}])
        runner = self.make_runner(mc)
        runner.scan_memory = {"found": {"stone": [[0, 0, 0]]}}
        runner.status()
        self.assertEqual(runner.death_count, 0)
        self.assertEqual(runner.scan_memory["found"]["stone"], [[0, 0, 0]])
        runner.status()
        self.assertEqual(runner.death_count, 0)
        runner.status()
        self.assertEqual(runner.death_count, 1)
        self.assertEqual(runner.scan_memory, {})

    def test_missing_death_counter_never_recounts_historical_signature(self):
        runner = self.make_runner(FakeMC([{"last_death": {"t": 10, "pos": [1, 2, 3]}},
                                          {"last_death": {"t": 20, "pos": [4, 5, 6]}},
                                          {"death_count": 7}, {"death_count": 8}]))
        runner.status()
        runner.status()
        runner.status()
        self.assertEqual(runner.death_count, 0)
        self.assertEqual(runner.seen_deaths, 7)
        runner.status()
        self.assertEqual(runner.death_count, 1)

    def test_stale_lava_void_expired_cannot_recover(self):
        now = time.time()
        specimen = {"pos": [1, 64, 3], "dropped_items_at": [1, 64, 3],
                    "t": int((now-20)*1000)}
        self.assertTrue(normalize_last_death(specimen, now=now)["recoverable"])
        self.assertIsNone(normalize_last_death(specimen, now=now, collected=True))
        self.assertIsNone(normalize_last_death(
            {**specimen, "t": int((now-301)*1000)}, now=now))
        for cause in ("fell out of the world", "tried to swim in lava", "void"):
            self.assertFalse(normalize_last_death(
                {**specimen, "cause": cause}, now=now)["recoverable"])
        self.assertFalse(normalize_last_death(
            {**specimen, "cause": "MC_Tripolicy24 drowned"}, now=now)["recoverable"])
        self.assertFalse(normalize_last_death(
            {**specimen, "pos": [1, 59, 3], "dropped_items_at": [1, 59, 3]},
            now=now, submerged_at_death=True)["recoverable"])

    def test_underwater_death_marks_corpse_unrecoverable(self):
        t = int(time.time() * 1000)
        mc = FakeMC([{"alive": True, "ready": True, "submerged": True,
                      "death_count": 0},
                     {"alive": True, "ready": True, "submerged": False,
                      "death_count": 1, "last_death": {
                          "pos": [1, 59, 3], "dropped_items_at": [1, 59, 3],
                          "cause": "hit by skeleton", "t": t}}])
        runner = self.make_runner(mc)
        runner.status()
        runner.status()
        state = runner.compact({"player": {"pos": [0, 64, 0]}, "inventory": []})
        self.assertFalse(state["last_death"]["recoverable"])

    def test_failed_corpse_recovery_is_never_retried(self):
        t = int(time.time() * 1000)
        death = {"pos": [0, 64, 0], "dropped_items_at": [0, 64, 0],
                 "cause": "slain by zombie", "t": t}
        mc = FakeMC([{"alive": True, "ready": True, "pos": [0, 64, 0]}])
        runner = self.make_runner(mc)
        runner.last_death = death
        runner.death_signature = (t, (0, 64, 0))
        state = {"last_death": normalize_last_death(death)}
        call = {"reason": "recover", "skill": "interact_world",
                "args": {"action": "recover_corpse", "pos": [0, 64, 0]}}
        result = runner.dispatch(call, {"inventory": []}, state)
        self.assertFalse(result["ok"])
        self.assertIn(runner.death_signature, runner.collected_deaths)
        self.assertIsNone(runner.compact({
            "player": {"pos": [0, 64, 0]}, "inventory": []})["last_death"])

    def test_preemptive_water_rescue_before_oxygen_is_critical(self):
        submerged = {"ready": True, "alive": True, "submerged": True,
                     "oxygen": 250, "pos": [1, 59, 2]}
        surfaced = {**submerged, "submerged": False, "oxygen": 380,
                    "pos": [1, 64, 2]}
        mc = FakeMC([submerged, submerged, surfaced])
        runner = self.make_runner(mc)
        final, events = runner.water_rescue(submerged)
        self.assertFalse(final["submerged"])
        self.assertEqual([e["kind"] for e in events],
                         ["water_float_enabled", "drowning_rescue"])
        postures = [body for path, body, method in mc.calls if path == "/posture"]
        self.assertEqual(postures, [{"jump": True}])

    def test_water_preemption_interrupts_long_skill_before_drowning(self):
        submerged = {"ready": True, "alive": True, "submerged": True,
                     "oxygen": 350, "pos": [1, 62, 2]}
        surfaced = {**submerged, "submerged": False, "oxygen": 400}
        mc = FakeMC([submerged, surfaced])
        runner = self.make_runner(mc)
        events = runner.safety_cb()
        self.assertTrue(any(e["kind"] == "drowning_rescue" for e in events))
        self.assertNotIn("/get_entities", [p for p, _, _ in mc.calls])

    def test_water_posture_is_released_on_land(self):
        land={"ready":True,"alive":True,"in_water":False,"submerged":False,
              "on_ground":True,"pos":[.5,64,.5]}
        mc=FakeMC([land])
        original=mc.call
        def call(path,body=None,**kwargs):
            if path=="/get_block":
                return {"result":{"name":"stone"}}
            return original(path,body,**kwargs)
        mc.call=call
        runner=self.make_runner(mc)
        runner._water_posture=True
        _,events=runner.water_rescue(land)
        self.assertEqual(events[0]["kind"],"water_float_released")
        self.assertFalse(runner._water_posture)
        self.assertEqual(mc.calls[-1][0:2],("/posture",{}))

    def test_monitor_proactively_floats_before_submersion(self):
        mc = FakeMC([])
        runner = self.make_runner(mc)
        runner.monitor_water_tick(mc, {
            "ready": True, "alive": True, "in_water": True,
            "submerged": False, "oxygen": 400, "jumping": True})
        self.assertTrue(runner._water_posture)
        self.assertEqual([c[0] for c in mc.calls], ["/posture"])
        self.assertEqual(mc.calls[0][1], {"jump": True})

    def test_monitor_interrupts_blocking_underwater_route(self):
        mc = FakeMC([])
        runner = self.make_runner(mc)
        runner._water_posture = True
        runner.monitor_water_tick(mc, {
            "ready": True, "alive": True, "in_water": True,
            "submerged": True, "oxygen": 19, "jumping": True,
            "busy": "move_to"})
        self.assertNotIn("/stop", [c[0] for c in mc.calls])
        runner.monitor_water_tick(mc, {
            "ready": True, "alive": True, "in_water": True,
            "submerged": True, "oxygen": 8, "jumping": True,
            "busy": "move_to"})
        self.assertEqual(mc.calls[-1][0], "/stop")
        self.assertEqual(runner.events[-1]["kind"], "water_route_interrupted")
        # A second half-second poll must not send repeated stop requests.
        runner.monitor_water_tick(mc, {
            "ready": True, "alive": True, "in_water": True,
            "submerged": True, "oxygen": 7, "jumping": True,
            "busy": "move_to"})
        self.assertEqual([c[0] for c in mc.calls].count("/stop"), 1)

    def test_monitor_restores_lost_jump_without_stopping_idle_bot(self):
        mc = FakeMC([])
        runner = self.make_runner(mc)
        runner._water_posture = True
        runner.monitor_water_tick(mc, {
            "ready": True, "alive": True, "in_water": True,
            "submerged": True, "oxygen": 6, "jumping": False,
            "busy": None})
        self.assertEqual([c[0] for c in mc.calls], ["/posture"])
        self.assertEqual(mc.calls[0][1], {"jump": True})
        self.assertEqual(runner.events[-1]["kind"], "water_float_restored")

    def test_foreign_oxygen_is_unknown_and_does_not_repeat_stop(self):
        mc = FakeMC([])
        runner = self.make_runner(mc)
        runner._water_posture = True
        contaminated = {"ready": True, "alive": True, "in_water": True,
                        "submerged": True, "oxygen": 400,
                        "oxygen_valid": False, "jumping": True,
                        "busy": "move_to"}
        runner.monitor_water_tick(mc, contaminated)
        self.assertNotIn("/stop", [c[0] for c in mc.calls])
        runner._submerged_since = time.monotonic() - 4
        runner.monitor_water_tick(mc, contaminated)
        self.assertEqual([c[0] for c in mc.calls], ["/stop"])
        self.assertFalse(runner.events[-1]["oxygen_valid"])
        runner._last_water_stop = 0
        runner.monitor_water_tick(mc, contaminated)
        self.assertEqual([c[0] for c in mc.calls].count("/stop"), 1)
        runner.monitor_water_tick(mc, {**contaminated, "submerged": False})
        runner.monitor_water_tick(mc, contaminated)
        self.assertEqual([c[0] for c in mc.calls].count("/stop"), 1)
        runner._submerged_since = time.monotonic() - 4
        runner.monitor_water_tick(mc, contaminated)
        self.assertEqual([c[0] for c in mc.calls].count("/stop"), 2)

    def test_unknown_air_exits_rescue_wait_before_drowning(self):
        submerged = {"ready": True, "alive": True, "in_water": True,
                     "submerged": True, "oxygen": None,
                     "oxygen_valid": False, "pos": [0, 59, 0]}
        mc = FakeMC([submerged])
        runner = self.make_runner(mc)
        final, events = runner.water_rescue(submerged)
        self.assertIsNone(final["oxygen"])
        self.assertEqual(events[-1]["kind"], "water_rescue_incomplete")
        self.assertEqual([c[0] for c in mc.calls].count("/status"), 6)

    def test_critical_air_exits_buoyancy_wait_early(self):
        submerged = {"ready": True, "alive": True, "in_water": True,
                     "submerged": True, "oxygen": 8, "pos": [0, 59, 0]}
        mc = FakeMC([{**submerged, "oxygen": 7}])
        runner = self.make_runner(mc)
        final, events = runner.water_rescue(submerged)
        self.assertEqual(final["oxygen"], 7)
        self.assertEqual(events[-1]["kind"], "water_rescue_incomplete")
        self.assertEqual([c[0] for c in mc.calls].count("/status"), 1)

    def test_monitor_releases_posture_after_reaching_land(self):
        land={"ready":True,"alive":True,"in_water":False,"submerged":False,
              "on_ground":True,"pos":[.5,64,.5]}
        mc=FakeMC([land])
        original=mc.call
        def call(path,body=None,**kwargs):
            if path=="/get_block":
                return {"result":{"name":"stone"}}
            return original(path,body,**kwargs)
        mc.call=call
        runner=self.make_runner(mc)
        runner._water_posture=True
        runner.monitor_water_tick(mc,land)
        self.assertFalse(runner._water_posture)
        self.assertEqual(mc.calls[-1][0:2],("/posture",{}))

    def test_water_escape_probes_then_swims_without_pathfinder(self):
        class WaterMC(FakeMC):
            def call(self, path, body=None, *, method="POST"):
                if path == "/get_block":
                    self.calls.append((path, body, method))
                    return {"ok": True, "result": {"name": "water"}}
                return super().call(path, body, method=method)
        status = {"ready": True, "alive": True, "in_water": True,
                  "submerged": True, "oxygen": 50, "pos": [0, 59, 0]}
        mc = WaterMC([status])
        runner = self.make_runner(mc)
        event = runner.emergency_swim(status)
        self.assertEqual(event["kind"], "water_escape_swim")
        controls = [c for c in mc.calls if c[0] == "/control"]
        self.assertEqual(len(controls), 1)
        self.assertTrue(controls[0][1]["forward"])
        self.assertTrue(controls[0][1]["jump"])
        self.assertEqual(controls[0][1]["ms"], 2000)
        self.assertFalse(runner._water_escape_active)

    def test_unknown_air_skips_slow_shore_pathfinder(self):
        class ShoreMC(FakeMC):
            def call(self, path, body=None, *, method="POST"):
                if path == "/find_blocks":
                    self.calls.append((path, body, method))
                    return {"ok": True, "result": {"blocks": [
                        {"name": "sand", "pos": [3, 63, 0]}]}}
                if path == "/get_block":
                    self.calls.append((path, body, method))
                    return {"ok": True, "result": {"name": "water"}}
                return super().call(path, body, method=method)
        wet = {"ready": True, "alive": True, "in_water": True,
               "submerged": True, "oxygen": 400, "oxygen_valid": False,
               "pos": [0, 59, 0]}
        mc = ShoreMC([wet])
        runner = self.make_runner(mc)
        self.assertEqual(runner.emergency_swim(wet)["kind"], "water_escape_swim")
        paths = [call[0] for call in mc.calls]
        self.assertIn("/control", paths)
        self.assertNotIn("/move_to", paths)

    def test_water_escape_never_swims_into_solid_wall(self):
        class WallMC(FakeMC):
            def call(self, path, body=None, *, method="POST"):
                if path == "/get_block":
                    self.calls.append((path, body, method))
                    return {"ok": True, "result": {"name": "stone"}}
                return super().call(path, body, method=method)
        mc = WallMC([])
        runner = self.make_runner(mc)
        event = runner.emergency_swim({"pos": [0, 59, 0]})
        self.assertEqual(event["kind"], "water_escape_blocked")
        self.assertNotIn("/control", [c[0] for c in mc.calls])

    def test_water_escape_prioritizes_verified_dry_shore(self):
        class ShoreMC(FakeMC):
            def call(self, path, body=None, *, method="POST"):
                if path == "/find_blocks":
                    self.calls.append((path, body, method))
                    return {"ok": True, "result": {"blocks": [
                        {"name": "grass_block", "pos": [5, 62, 2]}]}}
                if path == "/get_block":
                    self.calls.append((path, body, method))
                    return {"ok": True, "result": {"name":
                        "short_grass" if body["pos"][1] == 63 else "air"}}
                return super().call(path, body, method=method)
        landed = {"ready": True, "alive": True, "on_ground": True,
                  "in_water": False, "submerged": False, "pos": [5, 63, 2]}
        mc = ShoreMC([landed])
        runner = self.make_runner(mc)
        runner._water_posture = True
        event = runner.emergency_swim({"pos": [0, 59, 0],
                                       "oxygen": 20, "oxygen_valid": True})
        self.assertEqual(event["kind"], "water_escape_reached_shore")
        self.assertIn("/move_to", [c[0] for c in mc.calls])
        self.assertNotIn("/control", [c[0] for c in mc.calls])
        self.assertFalse(runner._water_posture)
        self.assertEqual(next(c[1]["types"] for c in mc.calls
                              if c[0] == "/find_blocks"), ["grass_block", "sand"])

    def test_water_escape_tries_second_shore_after_partial_move(self):
        class TwoShoreMC(FakeMC):
            def call(self, path, body=None, *, method="POST"):
                if path == "/find_blocks":
                    self.calls.append((path, body, method))
                    return {"ok": True, "result": {"blocks": [
                        {"name": "sand", "pos": [5, 63, 2]},
                        {"name": "grass_block", "pos": [-4, 63, 3]}]}}
                if path == "/get_block":
                    self.calls.append((path, body, method))
                    return {"ok": True, "result": {"name": "air"}}
                return super().call(path, body, method=method)
        wet = {"alive": True, "ready": True, "in_water": True,
               "submerged": False, "on_ground": False, "pos": [1, 62.5, 2],
               "oxygen": 20, "oxygen_valid": True}
        dry = {"alive": True, "ready": True, "in_water": False,
               "submerged": False, "on_ground": True, "pos": [-4, 64, 3]}
        mc = TwoShoreMC([wet, dry])
        runner = self.make_runner(mc)
        runner._water_posture = True
        event = runner.emergency_swim(wet)
        self.assertEqual(event["kind"], "water_escape_reached_shore")
        destinations = [c[1]["x"] for c in mc.calls if c[0] == "/move_to"]
        self.assertEqual(destinations, [5, -4])

    def test_water_escape_manual_swim_targets_verified_shore(self):
        class SwimMC(FakeMC):
            def call(self, path, body=None, *, method="POST"):
                if path == "/find_blocks":
                    self.calls.append((path, body, method))
                    return {"ok": True, "result": {"blocks": [
                        {"name": "grass_block", "pos": [5, 62, 0]}]}}
                if path == "/get_block":
                    self.calls.append((path, body, method))
                    return {"ok": True, "result": {"name": "air"}}
                return super().call(path, body, method=method)
        wet = {"ready": True, "alive": True, "on_ground": False,
               "in_water": True, "submerged": False, "pos": [0, 62, 0]}
        mc = SwimMC([wet])
        event = self.make_runner(mc).emergency_swim(wet)
        self.assertEqual(event["kind"], "water_escape_swim")
        self.assertEqual(event["direction"], [1, 0])
        self.assertEqual(len([c for c in mc.calls if c[0] == "/control"]), 1)

    def test_water_monitor_does_not_interrupt_manual_escape(self):
        mc = FakeMC([])
        runner = self.make_runner(mc)
        runner._water_escape_active = True
        runner._water_posture = True
        runner.monitor_water_tick(mc, {
            "ready": True, "alive": True, "in_water": True,
            "submerged": True, "oxygen": 30, "jumping": True})
        self.assertNotIn("/stop", [c[0] for c in mc.calls])

    def test_low_oxygen_step_swims_before_calling_policy(self):
        submerged = {"ready": True, "alive": True, "death_count": 0,
                     "in_water": True, "submerged": True,
                     "oxygen": 50, "pos": [0, 59, 0]}
        mc = FakeMC([submerged])
        runner = self.make_runner(mc)
        runner.emergency_swim = Mock(return_value={"kind": "water_escape_swim"})
        self.assertIsNone(runner.step())
        runner.emergency_swim.assert_called_once()
        self.assertEqual(runner.step_count, 0)

    def test_surface_water_does_not_preempt_policy(self):
        shallow = {"ready": True, "alive": True, "death_count": 0,
                   "in_water": True, "submerged": False, "on_ground": False,
                   "oxygen": 245, "pos": [5, 62.5, -1]}
        mc = FakeMC([shallow])
        runner = self.make_runner(mc)
        runner.emergency_swim = Mock(return_value={"kind": "water_escape_swim"})
        row = runner.step()
        self.assertIsNotNone(row)
        runner.emergency_swim.assert_not_called()
        self.assertEqual(runner.step_count, 1)
        self.assertFalse(any(e.get("kind") == "drowning_rescue"
                             for e in row["reflex_events"]))

    def test_gate_acceptance_requires_real_chain_and_full_duration(self):
        summary = {
            "duration_s": 607, "status": {"alive": True, "ready": True},
            "death_count": 0,
            "advancements_final": ["minecraft:story/mine_stone",
                                   "minecraft:story/upgrade_tools"],
            "advancements_gained": ["minecraft:story/mine_stone",
                                    "minecraft:story/upgrade_tools"]}
        rows = [
            {"skill_result": {"skill": "gather_block", "ok": True,
                              "progress": {"gained": {"jungle_log": 3,
                                                       "cobblestone": 8}}}},
            {"skill_result": {"skill": "craft_chain", "ok": True,
                              "progress": {"crafted": {"wooden_pickaxe": 1,
                                                        "stone_pickaxe": 1,
                                                        "furnace": 1}}}},
            {"skill_result": {"skill": "smelt_item", "ok": True,
                              "progress": {"gained": {"iron_ingot": 1}}}}
        ]
        self.assertTrue(assess_gate(1, summary, rows)["pass"])
        self.assertFalse(assess_gate(1, {**summary, "duration_s": 180}, rows)["pass"])
        self.assertTrue(assess_gate(1, summary, rows[:2])["pass"])
        self.assertFalse(assess_gate(1, {**summary,
            "advancements_final": []}, rows[:2])["pass"])
        self.assertFalse(assess_gate(1, {**summary, "death_count": 2}, rows)["pass"])
        underwater_failure = {
            "compact_state": {"player": {"submerged": True}},
            "skill_result": {"skill": "gather_block", "ok": False,
                             "error": "interrupted_by_danger", "progress": {}}}
        self.assertFalse(assess_gate(1, summary,
            rows + [underwater_failure] * 4)["pass"])

    def test_gate2_diagnostic_duration_is_not_gameplay_target(self):
        achieved = ["minecraft:story/mine_stone", "minecraft:story/upgrade_tools",
                    "minecraft:story/smelt_iron", "minecraft:story/iron_tools",
                    "minecraft:story/obtain_armor"]
        summary = {"duration_s": 1810,
                   "status": {"alive": True, "ready": True},
                   "advancements_final": achieved,
                   "advancements_gained": achieved}
        trace = [{"skill_result": {"skill": "scan_surroundings", "ok": True,
                                   "progress": {}}}]
        self.assertTrue(assess_gate(2, summary, trace)["pass"])
        self.assertTrue(assess_gate(2, {
            **summary, "advancements_gained": achieved[:4]}, trace)["pass"])
        self.assertFalse(assess_gate(2, {
            **summary, "advancements_gained": achieved[:3]}, trace)["gameplay_target_met"])
        self.assertTrue(assess_gate(2, {
            **summary, "death_count": 2}, trace)["pass"])
        self.assertFalse(assess_gate(2, {**summary, "duration_s": 1799}, trace)["pass"])
        self.assertFalse(assess_gate(2, summary, [])["pass"])

    def test_recovery_requires_observed_death_coordinate(self):
        state = {"last_death": {"recoverable": True, "dropped_items_at": [1, 64, 3]}}
        valid = {"reason": "recover", "skill": "interact_world",
                 "args": {"action": "recover_corpse", "pos": [1, 64, 3]}}
        self.assertTrue(_valid_recovery(valid, state))
        self.assertFalse(_valid_recovery(
            {**valid, "args": {"action": "recover_corpse", "pos": [100, 64, 3]}}, state))
        self.assertFalse(_valid_recovery(valid, {"last_death": None}))

    def test_b4_policy_allows_only_safe_recovery_override(self):
        class Teacher:
            def ask(self, *args, **kwargs):
                return {"reason": "retrieve", "skill": "interact_world",
                        "args": {"action": "recover_corpse", "pos": [1, 64, 3]}}, {}
        policy = DeathAwareTeacherPolicy(teacher=Teacher())
        state = {"last_death": {"recoverable": True, "dropped_items_at": [1, 64, 3]}}
        decision, problem = policy._ask(state)
        self.assertIsNone(problem)
        self.assertEqual(decision["args"]["action"], "recover_corpse")
        self.assertIsNotNone(policy._ask({"last_death": None})[1])

    def test_qoder_omitted_gather_count_normalizes_to_one_and_keeps_raw(self):
        class Teacher:
            def ask(self, *args, **kwargs):
                return {"reason": "collect", "skill": "gather_block",
                        "args": {"block_types": ["jungle_log"]}}, {}
        policy = DeathAwareTeacherPolicy(teacher=Teacher())
        decision, problem = policy._ask({"last_death": None})
        self.assertIsNone(problem)
        self.assertEqual(decision["args"]["count"], 1)
        self.assertNotIn("count", json.loads(policy.last_raw_model_output)["args"])

    def test_bad_action_result_does_not_terminate_loop(self):
        mc = FakeMC([{"ready": True, "alive": True, "pos": [0, 64, 0],
                      "dimension": "overworld", "death_count": 0}])
        runner = self.make_runner(mc)
        fake = Mock(return_value={"ok": False, "skill": "scan_surroundings",
                                  "progress": {}, "error": "not_found",
                                  "api_calls": 1, "elapsed_s": .1})
        import agent_v4.runner as module
        original = module.SKILLS["scan_surroundings"]
        module.SKILLS["scan_surroundings"] = fake
        self.addCleanup(lambda: module.SKILLS.__setitem__("scan_surroundings", original))
        row1 = runner.step()
        row2 = runner.step()
        self.assertEqual(runner.step_count, 2)
        self.assertFalse(row1["skill_result"]["ok"])
        self.assertFalse(row2["skill_result"]["ok"])
        path = Path(self.temp.name)/"b4test"/"distill_steps.jsonl"
        self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_stuck_warnings_and_skill_result_schema(self):
        result = {"ok": False, "skill": "explore_move", "progress": {},
                  "error": "partial_no_progress", "api_calls": 1, "elapsed_s": 0}
        self.assertIsNone(validate_skill_result(result))


if __name__ == "__main__":
    unittest.main()
