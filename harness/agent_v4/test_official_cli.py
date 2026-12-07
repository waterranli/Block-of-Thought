"""Offline contract tests: official mode must not silently login or mutate."""
from __future__ import annotations

from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from agent_v4 import official_cli
from agent_v4.runner import AgentV4Runner
from shared.core import ServiceError


STATUS = {"server": "survivaltest", "username": "water", "ready": True,
          "alive": True, "busy": None, "gamemode": "survival",
          "dimension": "overworld", "pos": [1, 64, 2]}


class OfficialCLITests(unittest.TestCase):
    def test_wrong_server_username_busy_and_mode_are_blocked(self):
        for change in ({"server": "lobby"}, {"username": "other"},
                       {"busy": "dig"}, {"gamemode": "spectator"},
                       {"alive": False}):
            with self.subTest(change=change), self.assertRaises(ServiceError):
                official_cli.validate_official_status(
                    {**STATUS, **change}, "survivaltest", "water")
        self.assertEqual(official_cli.validate_official_status(
            STATUS, "survivaltest", "water")["server"], "survivaltest")

    def test_token_is_private_and_never_echoed(self):
        with tempfile.TemporaryDirectory() as temp:
            f = Path(temp) / "token"
            f.write_text("private-example-token\n", encoding="utf-8")
            f.chmod(0o644)
            with self.assertRaises(ValueError):
                official_cli.token_from_file(f)
            f.chmod(0o600)
            self.assertEqual(official_cli.token_from_file(f), "private-example-token")
            link = Path(temp) / "symlink"
            link.symlink_to(f)
            with self.assertRaises(ValueError):
                official_cli.token_from_file(link)

    def test_run_requires_explicit_confirmation_and_official_url(self):
        for args in (["--mode", "run"],
                     ["--api-url", "https://evil.example/api/v1"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    official_cli.main(args)
                self.assertEqual(exc.exception.code, 2)

    def test_long_run_requires_separate_opt_in_and_keeps_budgets(self):
        invalid = [
            ["--mode", "run", "--confirm-live-actions", "--max-seconds", "3600"],
            ["--mode", "probe", "--allow-long-run"],
            ["--mode", "run", "--allow-long-run"],
            ["--mode", "run", "--confirm-live-actions", "--allow-long-run",
             "--max-seconds", "3601"],
        ]
        for args in invalid:
            with self.subTest(args=args), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    official_cli.main(args)
                self.assertEqual(error.exception.code, 2)
        with tempfile.TemporaryDirectory() as temp:
            token = Path(temp) / "token"
            token.write_text("dummy-test-token", encoding="utf-8")
            token.chmod(0o600)
            mc = Mock()
            mc.call.return_value = {"ok": True, "result": STATUS}
            runner = Mock()
            runner.advancement_ids.return_value = set()
            runner.run.return_value = {"steps": 0}
            with patch.object(official_cli, "Minecraft", return_value=mc), \
                 patch.object(official_cli, "acquire_scenario_lock", return_value=nullcontext()), \
                 patch.object(official_cli, "AgentV4Runner", return_value=runner), \
                 patch.object(official_cli, "DeathAwareTeacherPolicy") as teacher, \
                 patch.object(official_cli, "DistillRecorder"), redirect_stdout(io.StringIO()):
                official_cli.main(["--mode", "run", "--confirm-live-actions",
                                   "--allow-long-run", "--max-seconds", "3600",
                                   "--max-actions", "300", "--max-api-actions", "500",
                                   "--teacher-provider", "local-qwen",
                                   "--token-file", str(token),
                                   "--runs-root", str(Path(temp) / "runs")])
            self.assertEqual(runner.run.call_args.kwargs["max_seconds"], 3600)
            self.assertEqual(runner.run.call_args.kwargs["max_actions"], 300)
            self.assertEqual(teacher.call_args.kwargs["provider"], "local-qwen")

    def test_probe_is_read_only_and_does_not_construct_model(self):
        with tempfile.TemporaryDirectory() as temp:
            token_file = Path(temp) / "token"
            token_file.write_text("dummy-test-token", encoding="utf-8")
            token_file.chmod(0o600)
            mc = Mock()
            mc.call.return_value = {"ok": True, "result": STATUS}
            mc.observe.return_value = {"inventory": [], "visible_blocks": [],
                                       "nearby_entities": [], "recent_events": []}
            out = io.StringIO()
            with patch.object(official_cli, "Minecraft", return_value=mc), \
                 patch.object(official_cli, "acquire_scenario_lock", return_value=nullcontext()), \
                 patch.object(official_cli, "build_compact_state", return_value={"goal": "test"}), \
                 patch.object(official_cli, "DeathAwareTeacherPolicy") as teacher, \
                 redirect_stdout(out):
                official_cli.main(["--token-file", str(token_file),
                                   "--runs-root", str(Path(temp) / "runs")])
            report = json.loads(out.getvalue())
            self.assertEqual(report["mode"], "probe")
            self.assertEqual(report["game_api_actions"], 0)
            self.assertNotIn("dummy-test-token", out.getvalue())
            teacher.assert_not_called()
            self.assertEqual(mc.call.call_args.args[0], "/status")
            mc.close.assert_called_once()
            self.assertNotIn("_agent_v4_shaft_route_file", mc.__dict__)
            self.assertNotIn("/auth/login", str(mc.mock_calls))
            self.assertNotIn("/auth/logout", str(mc.mock_calls))

    def test_run_has_budget_and_uses_borrowed_token(self):
        with tempfile.TemporaryDirectory() as temp:
            token_file = Path(temp) / "token"
            token_file.write_text("dummy-test-token", encoding="utf-8")
            token_file.chmod(0o600)
            mc = Mock()
            mc.call.return_value = {"ok": True, "result": STATUS}
            runner = Mock()
            runner.observe.return_value = {"player": STATUS}
            runner.advancement_ids.return_value = {"minecraft:story/mine_stone"}
            runner.run.return_value = {"steps": 1}
            out = io.StringIO()
            with patch.object(official_cli, "Minecraft", return_value=mc), \
                 patch.object(official_cli, "acquire_scenario_lock", return_value=nullcontext()), \
                 patch.object(official_cli, "AgentV4Runner", return_value=runner), \
                 patch.object(official_cli, "DeathAwareTeacherPolicy") as teacher, \
                 patch.object(official_cli, "DistillRecorder"), redirect_stdout(out):
                official_cli.main(["--mode", "run", "--confirm-live-actions",
                                   "--max-api-actions", "2", "--max-actions", "1",
                                   "--token-file", str(token_file),
                                   "--runs-root", str(Path(temp) / "runs")])
            self.assertEqual(json.loads(out.getvalue())["target"], "official")
            self.assertEqual(runner.run.call_args.kwargs["max_actions"], 1)
            budget = mc.episode_checkpoint
            budget()
            budget()
            with self.assertRaises(ServiceError):
                budget()
            self.assertTrue(runner.run.call_args.kwargs["stop_condition"]())
            self.assertEqual(teacher.call_count, 1)
            mc.close.assert_called_once()
            self.assertNotIn("/auth/login", str(mc.mock_calls))

    def test_v5_official_run_constructs_llm_first_policy_only(self):
        with tempfile.TemporaryDirectory() as temp:
            token = Path(temp) / "token"
            token.write_text("dummy-test-token", encoding="utf-8")
            token.chmod(0o600)
            mc = Mock()
            mc.call.return_value = {"ok": True, "result": STATUS}
            runner = Mock()
            runner.advancement_ids.return_value = set()
            runner.run.return_value = {"steps": 0}
            with patch.object(official_cli, "Minecraft", return_value=mc), \
                 patch.object(official_cli, "acquire_scenario_lock", return_value=nullcontext()), \
                 patch.object(official_cli, "AgentV4Runner", return_value=runner) as runner_class, \
                 patch.object(official_cli, "DeathAwareTeacherPolicy") as v4, \
                 patch("agent_v4.policy_v5.V5TeacherPolicy") as v5, \
                 patch.object(official_cli, "DistillRecorder") as recorder, \
                 patch.object(official_cli, "_current_git_commit", return_value="test-commit-123"), \
                 redirect_stdout(io.StringIO()) as out:
                v5.return_value.prompt_version = "agent-v5.1-terrain-agency"
                official_cli.main(["--mode", "run", "--confirm-live-actions",
                                   "--policy-mode", "v5", "--teacher-provider", "local-qwen",
                                   "--max-seconds", "30", "--max-actions", "2",
                                   "--max-api-actions", "3", "--token-file", str(token),
                                   "--runs-root", str(Path(temp) / "runs")])
            v4.assert_not_called()
            v5.assert_called_once()
            self.assertEqual(v5.call_args.kwargs["provider"], "local-qwen")
            self.assertIs(runner_class.call_args.args[1], v5.return_value)
            self.assertEqual(recorder.call_args.kwargs["prompt_version"],
                             "agent-v5.1-terrain-agency")
            started = [c for c in recorder.return_value.log_event.call_args_list
                       if c.args[0] == "run_started"]
            self.assertEqual(len(started), 1)
            self.assertEqual(started[0].kwargs["git_commit"], "test-commit-123")
            self.assertEqual(json.loads(out.getvalue())["policy_mode"], "v5")
            self.assertNotIn("/auth/login", str(mc.mock_calls))
            saved = mc._agent_v4_shaft_route_file
            self.assertEqual(saved.parent, Path(temp) / "runs" / "_state")
            self.assertTrue(saved.parent.is_dir())
            shelter_saved = mc._agent_v4_shelter_file
            self.assertEqual(shelter_saved.parent, saved.parent)
            self.assertNotEqual(shelter_saved, saved)
            self.assertTrue(shelter_saved.name.startswith("shelter-"))
            self.assertNotEqual(saved, official_cli._shaft_state_path(
                Path(temp) / "runs", "survivaltest", "another_bot"))

    def test_runner_honors_stop_condition_without_step(self):
        runner = AgentV4Runner(Mock(), Mock(), Mock())
        runner.wait_ready = Mock(return_value=True)
        runner.step = Mock()
        with patch("agent_v4.runner.summarize_run", return_value={"stopped": True}):
            result = runner.run(max_seconds=10, max_actions=5,
                                stop_condition=lambda: True)
        self.assertTrue(result["stopped"])
        runner.step.assert_not_called()

    def test_unattended_loop_stops_on_consecutive_teacher_fallback(self):
        from types import SimpleNamespace
        from agent_v4.run_loop import run_agent_loop

        agent = Mock()
        agent.mc = SimpleNamespace()
        agent.poll_s = 0.0
        agent.step_count = 0
        def fake_step():
            agent.step_count += 1
            return {"parsed_decision": {"skill": "scan_surroundings", "fallback": True}}
        agent.step.side_effect = fake_step
        out = {}
        def fake_sum(a, begin, max_actions, stop_reason=None):
            out["stop_reason"] = stop_reason
            return out
        res = run_agent_loop(agent, max_seconds=float("inf"), max_actions=500, summarize=fake_sum)
        self.assertEqual(res["stop_reason"], "consecutive_teacher_fallback")
        self.assertEqual(agent.step_count, 15)


if __name__ == "__main__":
    unittest.main()
