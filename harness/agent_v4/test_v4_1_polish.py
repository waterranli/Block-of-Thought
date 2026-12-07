"""Fast, offline contract tests for the V4.1 efficiency fixes."""
from collections import Counter
from pathlib import Path
from unittest import TestCase, mock

from agent_v4.obs_builder import _entities
from agent_v4.reachability import cache_for
from agent_v4.schema import CANONICAL_ERRORS, normalize_error
from agent_v4.skills_resource import smelt_item
from agent_v4.skills_world import combat_engage, explore_move


class Furnace:
    def __init__(self, *, logs=0, planks=0):
        self.inv = Counter({"raw_iron": 5, "jungle_log": logs, "jungle_planks": planks})
        self.input_count = self.fuel_count = 0
        self.actions = []

    def call(self, path, body=None, **kwargs):
        self.actions.append((path, body))
        if path == "/inventory":
            return {"ok": True, "result": {"items": [
                {"name": k, "count": v} for k, v in self.inv.items() if v > 0]}}
        if path == "/craft":
            assert body["item"] == "jungle_planks"
            assert body["count"] % 4 == 0
            self.inv["jungle_log"] -= body["count"] // 4
            self.inv["jungle_planks"] += body["count"]
        elif path == "/window/view":
            cooked = min(self.input_count, int(self.fuel_count * 1.5))
            return {"ok": True, "result": {"sections": {
                "input": [], "fuel": [],
                "output": [{"name": "iron_ingot", "count": cooked}] if cooked else []}}}
        elif path == "/window/act":
            for op in body["ops"]:
                if op["op"] == "put":
                    self.inv[op["item"]] -= op["count"]
                    if op["to"] == "input":
                        self.input_count += op["count"]
                    if op["to"] == "fuel":
                        self.fuel_count += op["count"]
                elif op["op"] == "take":
                    self.inv["iron_ingot"] += min(
                        self.input_count, int(self.fuel_count * 1.5))
        return {"ok": True, "result": {}}


class CombatWorld:
    def __init__(self):
        self.calls = []

    def call(self, path, body=None, **kwargs):
        self.calls.append((path, body))
        if path == "/attack":
            return {"ok": True, "result": {"hits": 0, "killed": False}}
        return {"ok": True, "result": {}}


class StairWorld:
    def __init__(self):
        self.calls = []

    def call(self, path, body=None, **kwargs):
        self.calls.append((path, body))
        if path == "/get_block":
            return {"ok": True, "result": {
                "name": "stone" if body["pos"][1] <= 10 else "air"}}
        if path == "/move_to" and body["x"] == .5:
            return {"ok": False, "error": {"code": "path_not_found"}}
        if path == "/move_to":
            return {"ok": True, "result": {
                "pos": [body["x"] + .5, body["y"], body["z"] + .5]}}
        return {"ok": True, "result": {}}


class PolishTests(TestCase):
    def test_eight_canonical_errors(self):
        self.assertEqual(len(CANONICAL_ERRORS), 8)
        for raw in ("ore_vertical_only", "target_not_visible", "missing_fuel",
                    "need_better_tool", "hazard_water_or_lava_ahead",
                    "interrupted_by_danger", "invalid_direction",
                    "smelt_timeout", "dig_unverified", "unknown_future_error"):
            code, detail = normalize_error(raw)
            self.assertIn(code, CANONICAL_ERRORS)
            self.assertEqual(detail, raw if code != raw else None)
        self.assertEqual(normalize_error(None), (None, None))

    def test_log_converted_to_planks_and_five_iron_smelted(self):
        mc = Furnace(logs=1, planks=1)
        with mock.patch("agent_v4.craft_smelt._find_station", return_value=True):
            result = smelt_item(mc, {}, {"input_item": "raw_iron", "count": 5})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"]["gained"], {"iron_ingot": 5})
        self.assertEqual(result["progress"]["logs_to_planks"], {"jungle_log": 1})
        self.assertIn("/craft", [p for p, _ in mc.actions])

    def test_partial_smelt_when_fuel_is_short(self):
        mc = Furnace(planks=1)
        with mock.patch("agent_v4.craft_smelt._find_station", return_value=True):
            result = smelt_item(mc, {}, {"input_item": "raw_iron", "count": 5})
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["progress"]["partial_due_to_fuel"])
        self.assertEqual(result["progress"]["requested"], 5)
        self.assertEqual(result["progress"]["cooked"], 1)

    def test_hits_zero_cools_entity_and_observation_excludes_it(self):
        mc = CombatWorld()
        mob = {"id": 42, "name": "zombie", "type": "hostile",
               "dist": 2, "pos": [1.5, 64, .5]}
        obs = {"player": {"pos": [.5, 64, .5], "health": 20},
               "nearby": {"entities": [mob]}, "inventory": {}}
        result = combat_engage(mc, obs, {"entity_id": 42})
        self.assertFalse(result["ok"])
        self.assertIn(result["error"], CANONICAL_ERRORS)
        self.assertEqual(next(body for path, body in mc.calls
                              if path == "/attack")["timeout"], 4500)
        cache = cache_for(mc, [.5, 64, .5])
        self.assertTrue(cache.entity_blocked(42))
        self.assertEqual(_entities({"nearby_entities": [mob]},
                                   [.5, 64, .5], cache=cache)[0], [])
        self.assertEqual(len([p for p, _ in mc.calls if p == "/attack"]), 1)

    def test_underground_up_moves_on_supported_stair(self):
        mc = StairWorld()
        obs = {"player": {"pos": [.5, 10, .5]},
               "inventory": {"stone_pickaxe": 1}}
        result = explore_move(mc, obs, {"direction": "up"})
        self.assertTrue(result["ok"], result)
        self.assertGreaterEqual(result["progress"]["steps_completed"], 1)
        self.assertGreater(result["progress"]["y_to"], 10)
        self.assertTrue(any(path == "/move_to" and body["timeout"] == 6000
                            for path, body in mc.calls))

    def test_module_size(self):
        root = Path(__file__).parent
        for name, limit in (("runner.py", 320), ("mining.py", 250),
                            ("reachability.py", 120)):
            self.assertLessEqual(len((root / name).read_text().splitlines()),
                                 limit, name)


class ContinuousLocalRunTests(TestCase):
    def test_unlimited_continues_beyond_old_action_and_stall_budgets(self):
        from types import SimpleNamespace
        from agent_v4.run_loop import run_agent_loop
        agent=mock.Mock()
        agent.mc=SimpleNamespace()
        agent.step_count=10000
        agent.poll_s=.1
        agent.errors=Counter(invalid_token=4,not_connected=4)
        agent._water_watch_thread=None
        calls=[]
        def step():
            calls.append(1)
            if len(calls)<=121:return None
            if len(calls)==123:raise KeyboardInterrupt
            agent.step_count+=1
            return {}
        agent.step.side_effect=step
        with mock.patch("agent_v4.run_loop.time.sleep"),mock.patch("agent_v4.run_loop.summarize_run") as summary:
            run_agent_loop(agent,max_seconds=float("inf"),max_actions=None)
        self.assertEqual(len(calls),123)
        self.assertEqual(agent.step_count,10001)
        self.assertEqual(summary.call_args.kwargs["stop_reason"],"manual_stop")
        self.assertFalse(hasattr(agent.mc,"_agent_v4_run_deadline"))

    def test_finite_budget_still_stops_at_requested_step(self):
        from types import SimpleNamespace
        from agent_v4.run_loop import run_agent_loop
        agent=mock.Mock()
        agent.mc=SimpleNamespace()
        agent.step_count=2
        agent._water_watch_thread=None
        def step():
            agent.step_count+=1
            return {}
        agent.step.side_effect=step
        with mock.patch("agent_v4.run_loop.summarize_run") as summary:
            run_agent_loop(agent,max_seconds=600,max_actions=3)
        self.assertEqual(agent.step_count,3)
        self.assertIsNone(summary.call_args.kwargs["stop_reason"])

    def test_official_cannot_enable_unlimited_actions(self):
        from agent_v4.gate_cli import main
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            main(["--official","--no-action-limit"])
