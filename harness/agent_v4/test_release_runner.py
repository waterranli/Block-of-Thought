import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from agent_v4.run import main

class ReleaseRunnerTests(unittest.TestCase):
    def args(self, path, endpoint='http://127.0.0.1:18900/api/v1'):
        return ['--api-url', endpoint, '--token-file', str(path/'token'), '--expect-server', 'test-world', '--expect-username', 'test-bot', '--runs-root', str(path/'runs')]

    def test_probe_does_not_construct_policy_or_run(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root); token=path/'token'; token.write_text('dummy-token'); token.chmod(0o600)
            with patch('agent_v4.run.Minecraft') as mc, patch('agent_v4.run.V5TeacherPolicy') as policy:
                mc.return_value.call.return_value={'result': {'server':'test-world','username':'test-bot','ready':True,'alive':True,'busy':None,'gamemode':'survival'}}
                main(self.args(path))
                mc.return_value.call.assert_called_once_with('/status',method='GET')
                policy.assert_not_called()
                mc.return_value.close.assert_called_once()

    def test_rejects_nonlocal_http(self):
        with tempfile.TemporaryDirectory() as root, patch('agent_v4.run.Minecraft') as mc:
            with self.assertRaises(SystemExit): main(self.args(Path(root),'http://example.org/api/v1'))
            mc.assert_not_called()

    def test_live_run_is_bounded(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root); token=path/'token'; token.write_text('dummy-token'); token.chmod(0o600)
            with patch('agent_v4.run.Minecraft') as mc, patch('agent_v4.run.V5TeacherPolicy'), patch('agent_v4.run.DistillRecorder'), patch('agent_v4.run.AgentV4Runner') as runner:
                mc.return_value.call.return_value={'result': {'server':'test-world','username':'test-bot','ready':True,'alive':True,'busy':None,'gamemode':'survival'}}
                runner.return_value.advancement_ids.return_value=[]; runner.return_value.run.return_value={}
                main(self.args(path)+['--confirm-live-actions','--max-seconds','10','--max-actions','2','--max-api-actions','3'])
                self.assertEqual(runner.return_value.run.call_args.kwargs['max_seconds'],10)
                self.assertEqual(runner.return_value.run.call_args.kwargs['max_actions'],2)
                self.assertEqual(mc.return_value.episode_checkpoint.__self__.limit,3)
