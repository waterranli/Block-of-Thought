"""V4.5 safety and official-mode contracts; all tests are offline."""
import contextlib
import argparse
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_v4.gate_cli import main as gate_main, official_credentials
from agent_v4.mining import plug_cave_water
from agent_v4.reflex import _trusted_oxygen, _critical_or_unknown_air
from agent_v4.schema import detect_stuck_warning, SKILL_NAMES, CANONICAL_ERRORS
from agent_v4.skills_resource import mine_down
from agent_v4.skills_world import combat_engage
from agent_v4.test_b2_world import FakeMinecraft, obs, mob


class WaterGrid:
    def __init__(self, large=False):
        self.blocks = {(3, 40, 0): "water"}
        for x, z in ([(2, 0), (4, 0), (3, 1)] if large else [(4, 0)]):
            self.blocks[(x, 40, z)] = "water"
        self.calls = []
        self.stock = {"cobblestone": 5, "stone_pickaxe": 1}
    def call(self, path, body=None, *, method="POST"):
        self.calls.append((path, body))
        if path == "/get_block":
            return {"result": {"name": self.blocks.get(tuple(body["pos"]), "air")}}
        if path == "/inventory":
            return {"result": {"held": {"name": "stone_pickaxe"},
                               "items": [{"name": k, "count": n}
                                         for k, n in self.stock.items()]}}
        if path == "/place":
            self.blocks[tuple(body["pos"])] = body["item"]
            return {"result": {"placed": body["item"], "pos": body["pos"]}}
        return {"result": {}}


class OfficialFixTests(unittest.TestCase):
    def test_saved_token_preferred_when_no_password_and_kept_private(self):
        with tempfile.TemporaryDirectory() as directory:
            token_file = Path(directory) / "token"
            token_file.write_text("a" * 64, encoding="utf-8")
            token_file.chmod(0o600)
            args = SimpleNamespace(api_url="https://contest.example/api/v1",
                                   username=None, official_token_file=token_file)
            with patch.dict("os.environ", {"MC_OFFICIAL_USERNAME": "",
                                         "MC_OFFICIAL_PASSWORD": ""}):
                url, username, password, token = official_credentials(
                    Path(directory) / "missing.json", args, argparse.ArgumentParser())
            self.assertEqual(url, args.api_url)
            self.assertIsNone(username)
            self.assertIsNone(password)
            self.assertEqual(token, "a" * 64)

    def test_oxygen_pollution_filtered_and_timed_fallback(self):
        for val in (None, -1, 384, 396, 400, float("nan")):
            self.assertIsNone(_trusted_oxygen({"oxygen": val}))
            self.assertFalse(_critical_or_unknown_air({"oxygen": val}, 2.9))
            self.assertTrue(_critical_or_unknown_air({"oxygen": val}, 3))
        self.assertTrue(_critical_or_unknown_air({"oxygen": 10}))
        self.assertFalse(_critical_or_unknown_air({"oxygen": 11}))
        self.assertEqual(_trusted_oxygen({"oxygen": 20}), 20)

    def test_missing_pickaxe_correction_stops_repeated_mining(self):
        class MineFake:
            def __init__(self, items):
                self.items = items
            def call(self, path, body=None, *, method="POST"):
                if path == "/inventory":
                    return {"result": {"items": [
                        {"name": name, "count": qty} for name, qty in self.items.items()]}}
                raise AssertionError(path)
        state = {"player": {"pos": [0, 85, 0],"terrain":{"state":"underground"}}, "inventory": {}}
        result = mine_down(MineFake({"cobblestone": 3, "oak_log": 1}), state,
                           {"target_y": 20, "steps": 3})
        self.assertEqual(result["error"], "need_better_tool")
        self.assertIn('craft_chain(item="stone_pickaxe")',
                      result["progress"]["next_step_hint"])
        warn = detect_stuck_warning([{"skill": "mine_down", **result}] * 2)
        self.assertIn('craft_chain(item="stone_pickaxe")', warn)
        result = mine_down(MineFake({"cobblestone": 3}), state,
                           {"target_y": 20, "steps": 3})
        self.assertIn('explore_move(direction="up", distance=12)',
                      result["progress"]["next_step_hint"])

    def test_combat_execution_respects_model_attack_even_at_low_health(self):
        for hp, tod, inventory in ((10, 2000, {"iron_sword": 1}),
                                   (20, 16000, {})):
            mc = FakeMinecraft()
            state = obs(health=hp, inventory=inventory,
                        entities=[mob("zombie", 3, 3)])
            state["player"]["time_of_day"] = tod
            combat_engage(mc, state, {"mode": "attack", "entity_id": 3})
            self.assertIn("/attack", mc.paths())
        mc = FakeMinecraft(answers={
            "/attack": {"ok": True, "result": {"hits": 1, "killed": True}}})
        state = obs(health=15, entities=[mob("sheep", 8, 2, kind="passive")])
        state["player"]["time_of_day"] = 6000
        combat_engage(mc, state, {"mode": "attack", "entity_id": 8})
        self.assertIn("/attack", mc.paths())
        self.assertIn("/attack", self._low_hp_sheep().paths())

    @staticmethod
    def _low_hp_sheep():
        mc = FakeMinecraft()
        state = obs(health=6, entities=[mob("sheep", 8, 2, kind="passive")])
        combat_engage(mc, state, {"mode": "attack", "entity_id": 8})
        return mc

    def test_local_spring_and_large_aquifer_bounded_seal(self):
        local = WaterGrid()
        result = plug_cave_water(local, [0, 40, 0], [3, 40, 0],
                                 local.stock, max_blocks=50, underground=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["kind"], "plug_spring")
        self.assertEqual(result["placed"], [[3, 40, 0]])
        self.assertEqual(local.blocks[(3, 40, 0)], "cobblestone")
        self.assertEqual(local.calls[-1][1]["item"], "stone_pickaxe")
        large = WaterGrid(large=True)
        result = plug_cave_water(large, [0, 40, 0], [3, 40, 0], large.stock,
                                 tunnel_entrance=[2, 40, 0], max_blocks=50, underground=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["kind"], "seal_tunnel")
        self.assertLessEqual(len(result["placed"]), 2)
        self.assertNotIn([0, 40, 0], result["placed"])
        self.assertNotIn([0, 41, 0], result["placed"])
        denied = plug_cave_water(WaterGrid(), [3, 40, 0], [3, 40, 0],
                                 {"cobblestone": 5}, underground=True)
        self.assertEqual(denied["error"], "player_occupied_cell")

    def test_official_cli_mock_login_relogin_and_artifacts(self):
        self.assertEqual(len(SKILL_NAMES), 8)
        self.assertEqual(len(CANONICAL_ERRORS), 8)
        class FakeMC:
            instances = []
            def __init__(self, url):
                self.url, self.logins, self.closed = url, [], False
                self.instances.append(self)
            def login_local(self, username, password):
                self.logins.append((username, password))
            def close(self):
                self.closed = True
        class FakePolicy:
            def __init__(self, **kwargs): pass
            def close(self): pass
        class FakeRunner:
            def __init__(self, mc, policy, recorder, *, relogin):
                self.recorder, self.relogin = recorder, relogin
                self.latest_obs = {}
                self.advancements_initial = set()
                self.advancements_final = set()
            def observe(self): return {"player": {}}
            def compact(self, raw): return {}
            def advancement_ids(self): return set()
            def run(self, **kwargs):
                self.relogin()  # verifies the same official reauthentication path
                self.recorder.path.write_text("", encoding="utf-8")
                return {"run_id": self.recorder.run_id, "duration_s": 1,
                        "steps": 0, "death_count": 0, "events": [],
                        "final_inventory": {}, "stop_reason": "test"}
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            with patch.dict("os.environ", {"MC_OFFICIAL_USERNAME": "demo_user",
                                         "MC_OFFICIAL_PASSWORD": "demo_secret"},
                            clear=False), patch("agent_v4.gate_cli.Minecraft", FakeMC), patch(
                                "agent_v4.runner.AgentV4Runner", FakeRunner), patch(
                                "agent_v4.runner.DeathAwareTeacherPolicy", FakePolicy), patch(
                                "agent_v4.gate_cli.acquire_scenario_lock",
                                return_value=contextlib.nullcontext()), contextlib.redirect_stdout(output):
                gate_main(["--official", "--api-url", "https://contest.example/api/v1",
                           "--max-seconds", "10", "--runs-root", directory])
            mc = FakeMC.instances[-1]
            self.assertEqual(len(mc.logins), 2)
            self.assertTrue(mc.closed)
            run = next(Path(directory).iterdir())
            for name in ("distill_steps.jsonl", "events.jsonl",
                         "summary.json", "DIAG_REPORT.md"):
                self.assertTrue((run / name).is_file(), name)
            self.assertNotIn("demo_secret", (run / "summary.json").read_text())
            self.assertEqual(json.loads((run / "summary.json").read_text())
                             ["acceptance"]["status"], "diagnostic_only")


if __name__ == "__main__":
    unittest.main()
