"""Offline competition integration checks; no network or actual gameplay."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from agent_v4 import official_cli
from shared.core import ServiceError


class CompetitionEntryTests(unittest.TestCase):
    def test_requires_explicit_identity_and_local_model(self):
        with tempfile.TemporaryDirectory() as d:
            args = ['--expect-server', 'fixture-final', '--expect-username', 'fixture-player', '--runs-root', d]
            for argv in ([], args+['--teacher-provider','qoder'], args+['--policy-mode','v4'],
                         args+['--mode','run'], args+['--max-seconds','28801'], args+['--allow-long-run'],
                         args+['--runs-root',str(official_cli.ROOT/'runs'/'old')]):
                with self.subTest(argv=argv), redirect_stderr(io.StringIO()), patch.object(official_cli,'Minecraft') as mc:
                    with self.assertRaises(SystemExit):
                        official_cli.main(argv, competition=True)
                    mc.assert_not_called()

    def test_full_duration_local_model_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); token=root/'token'; token.write_text('mock-token'); token.chmod(0o600)
            mc=Mock(); mc.call.return_value={'result':{'server':'fixture-final','username':'fixture-player','ready':True,'alive':True,'busy':None,'gamemode':'survival'}}
            runner=Mock(); runner.advancement_ids.return_value=set(); runner.run.return_value={}
            args=['--mode','run','--confirm-live-actions','--expect-server','fixture-final','--expect-username','fixture-player','--runs-root',str(root/'runs'),'--token-file',str(token)]
            with patch.object(official_cli,'Minecraft',return_value=mc), patch.object(official_cli,'acquire_scenario_lock',return_value=nullcontext()), patch.object(official_cli,'AgentV4Runner',return_value=runner), patch.object(official_cli,'DistillRecorder'), patch('agent_v4.policy_v5.V5TeacherPolicy') as policy, patch.object(official_cli,'DeathAwareTeacherPolicy') as old, redirect_stdout(io.StringIO()):
                official_cli.main(args, competition=True)
                self.assertEqual(runner.run.call_args.kwargs['max_seconds'],28800)
                self.assertEqual(policy.call_args.kwargs['provider'],'local-qwen27b')
                old.assert_not_called()
                self.assertNotIn('/auth/login',str(mc.mock_calls))
                self.assertEqual(mc._agent_v4_world_memory_file.parent,root/'runs'/'_state')
                mc.call.return_value['result']['server']='wrong-world'
                policy.reset_mock(); runner.reset_mock()
                with self.assertRaises(ServiceError):
                    official_cli.main(args, competition=True)
                policy.assert_not_called(); runner.run.assert_not_called()
