"""Portable, bounded runner for an explicitly authorized Minecraft Bot."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import time
import uuid
from urllib.parse import urlparse
from .official_cli import ActionBudget, token_from_file, validate_official_status
from .policy_v5 import V5TeacherPolicy
from .recorder import DistillRecorder
from .runner import AgentV4Runner
from shared.core import Minecraft, acquire_scenario_lock


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--api-url', required=True)
    p.add_argument('--token-file', type=Path, required=True)
    p.add_argument('--expect-server', required=True)
    p.add_argument('--expect-username', required=True)
    p.add_argument('--provider', choices=('local-qwen27b','local-qwen','official','qoder'), default='local-qwen27b')
    p.add_argument('--model-root', type=Path, default=Path.home()/'.config/block-of-thought')
    p.add_argument('--runs-root', type=Path, default=Path('runs'))
    p.add_argument('--goal', default='Survive and complete Minecraft advancements')
    p.add_argument('--max-seconds', type=int, default=600)
    p.add_argument('--max-actions', type=int, default=100)
    p.add_argument('--max-api-actions', type=int, default=2000)
    p.add_argument('--confirm-live-actions', action='store_true')
    a = p.parse_args(argv)
    url = urlparse(a.api_url)
    if url.username or url.password or url.query or url.fragment or url.path.rstrip('/') != '/api/v1' or not url.hostname or not (url.scheme == 'https' or (url.scheme == 'http' and url.hostname in ('127.0.0.1','::1'))):
        p.error('Use an explicit HTTPS /api/v1 endpoint, or a loopback HTTP endpoint')
    if not 1 <= a.max_seconds <= 28800 or not 1 <= a.max_actions <= 100000 or not 1 <= a.max_api_actions <= 1000000:
        p.error('Invalid run budget')
    token = token_from_file(a.token_file)
    a.runs_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    mc = Minecraft(a.api_url, token=token)
    policy = None
    try:
        with acquire_scenario_lock(a.runs_root):
            status = mc.call('/status', method='GET').get('result')
            validate_official_status(status, a.expect_server, a.expect_username)
            if not a.confirm_live_actions:
                print(json.dumps({'ready': True, 'mode': 'probe'}))
                return
            budget = ActionBudget(limit=a.max_api_actions, deadline=time.monotonic()+a.max_seconds)
            mc.episode_checkpoint = budget.check
            policy = V5TeacherPolicy(provider=a.provider, model_root=a.model_root)
            run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
            recorder = DistillRecorder(run_id, a.runs_root, prompt_version=policy.prompt_version)
            runner = AgentV4Runner(mc, policy, recorder, goal=a.goal)
            runner.advancements_initial = runner.advancement_ids()
            runner.advancements_final = set(runner.advancements_initial)
            result = runner.run(max_seconds=a.max_seconds, max_actions=a.max_actions, stop_condition=budget.exhausted)
            print(json.dumps(result, ensure_ascii=False, default=str))
    finally:
        if policy is not None:
            policy.close()
        mc.close()


if __name__ == '__main__':
    main()
