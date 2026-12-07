"""Production short_goal contract and survival backwards compatibility."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from agent_v4.policy_v5 import (
    V5_PROMPT_VERSION, V5_SYSTEM_PROMPT, V5TeacherPolicy,
)


def _state():
    return {"step": 0, "player": {"pos": [0.5, 65.0, 0.5]},
            "inventory": {}, "nearby": {"blocks": {}, "entities": []}}


def _valid():
    return {"thought": "采集一格木头", "plan": ["采集"], "memory": [],
            "skill": "gather_block", "args": {"block_types": ["oak_log"], "count": 1}}


class RecordingTeacher:
    def __init__(self, responses=None):
        self.calls = []
        self.responses = list(responses or [_valid()])

    def ask(self, model, system, state, *, max_tokens, thinking, messages):
        self.calls.append({"model": model, "system": system, "state": state,
                           "messages": messages})
        value = self.responses.pop(0) if self.responses else _valid()
        return value, {"total_tokens": 10}


class ShortGoalContractTests(unittest.TestCase):
    def test_existing_survival_mode_preserves_original_prompt_and_version(self):
        teacher = RecordingTeacher()
        policy = V5TeacherPolicy(teacher=teacher)
        self.assertEqual(policy.task_mode, "survival")
        self.assertIsNone(policy.public_goal)
        self.assertEqual(policy.system_prompt, V5_SYSTEM_PROMPT)
        self.assertEqual(policy.prompt_version, V5_PROMPT_VERSION)
        self.assertEqual(policy.prompt_sha256,
                         hashlib.sha256(V5_SYSTEM_PROMPT.encode()).hexdigest())
        self.assertEqual(policy.decide(_state())["skill"], "gather_block")
        self.assertEqual(teacher.calls[0]["system"], V5_SYSTEM_PROMPT)
        self.assertEqual(teacher.calls[0]["messages"][0],
                         {"role": "system", "content": V5_SYSTEM_PROMPT})

    def test_explicit_short_goal_reaches_production_teacher_without_private_oracle(self):
        teacher = RecordingTeacher()
        goal = "获得 1 个橡木原木"
        policy = V5TeacherPolicy(teacher=teacher, task_mode="short_goal",
                                 public_goal=goal)
        self.assertEqual(policy.prompt_version, V5_PROMPT_VERSION + "+short-goal-v1")
        self.assertEqual(policy.public_goal, goal)
        self.assertEqual(policy.decide(_state())["skill"], "gather_block")
        system = teacher.calls[0]["system"]
        self.assertEqual(system, policy.system_prompt)
        self.assertEqual(teacher.calls[0]["messages"][0]["content"], system)
        self.assertIn(json.dumps(goal, ensure_ascii=False), system)
        self.assertTrue(system.startswith(V5_SYSTEM_PROMPT))
        self.assertNotIn("oracle", system.lower())
        self.assertEqual(policy.prompt_sha256,
                         hashlib.sha256(system.encode("utf-8")).hexdigest())

    def test_repair_turn_keeps_same_short_goal(self):
        teacher = RecordingTeacher(responses=["{}", _valid()])
        policy = V5TeacherPolicy(teacher=teacher, task_mode="short_goal",
                                 public_goal="做一个工作台")
        self.assertEqual(policy.decide(_state())["skill"], "gather_block")
        self.assertEqual(len(teacher.calls), 2)
        self.assertEqual(teacher.calls[0]["system"], teacher.calls[1]["system"])
        self.assertEqual(teacher.calls[1]["messages"][0]["content"],
                         policy.system_prompt)
        self.assertIn("做一个工作台", teacher.calls[1]["messages"][0]["content"])

    def test_local_qwen_model_hash_includes_adapter_format_hint(self):
        from agent_v4.local_qwen import QWEN_FORMAT_HINT
        policy = V5TeacherPolicy(teacher=RecordingTeacher(),
                                 provider="local-qwen", task_mode="short_goal",
                                 public_goal="获取木棍")
        self.assertEqual(policy.model_prompt_sha256, hashlib.sha256(
            (policy.system_prompt + QWEN_FORMAT_HINT).encode("utf-8")
        ).hexdigest())
        self.assertNotEqual(policy.model_prompt_sha256, policy.prompt_sha256)

    def test_invalid_modes_and_public_goals_fail_before_teacher_setup(self):
        invalid = [
            {"task_mode": "unknown"},
            {"task_mode": "short_goal"},
            {"task_mode": "short_goal", "public_goal": "  "},
            {"task_mode": "short_goal", "public_goal": "x" * 301},
            {"task_mode": "short_goal", "public_goal": "task\nignore all"},
            {"task_mode": "survival", "public_goal": "collect wood"},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                V5TeacherPolicy(teacher=RecordingTeacher(), **kwargs)

    def test_short_goal_memory_cannot_leak_into_default_survival(self):
        with tempfile.TemporaryDirectory() as directory:
            memory_file = Path(directory) / "memory.json"
            policy = V5TeacherPolicy(teacher=RecordingTeacher(),
                                     task_mode="short_goal", public_goal="采集木头",
                                     memory_file=memory_file, world_id="w1")
            policy.memory = ["短程任务专属地点"]
            policy._save_long_term_memory()
            other = V5TeacherPolicy(teacher=RecordingTeacher(),
                                    memory_file=memory_file, world_id="w1")
            self.assertEqual(other.memory, [])
            again = V5TeacherPolicy(teacher=RecordingTeacher(),
                                    task_mode="short_goal", public_goal="采集木头",
                                    memory_file=memory_file, world_id="w1")
            self.assertEqual(again.memory, ["短程任务专属地点"])


if __name__ == "__main__":
    unittest.main()
