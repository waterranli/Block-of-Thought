"""Policy retry and append-only recording without external services."""
import json
import tempfile
import unittest
from pathlib import Path

from harness.agent_v4.policy import POLICY_SYSTEM, TeacherPolicy, LocalPolicy
from harness.agent_v4.recorder import (DistillRecorder, record_policy_decision,
                                      record_skill_dispatch)


VALID = {"reason": "采木", "skill": "gather_block",
         "args": {"block_types": ["oak_log"], "count": 3}}


class FakeTeacher:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = []

    def ask(self, model, system, state, **kwargs):
        self.calls.append((model, system, state, kwargs))
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return answer, {"prompt_tokens": 123}


class TeacherInvalidJson(Exception):
    code = "teacher_invalid_json"


class TestPolicy(unittest.TestCase):
    def test_prompt_requires_wood_and_food_before_mining(self):
        self.assertIn("≥6原木", POLICY_SYSTEM)
        self.assertIn("≥16木板", POLICY_SYSTEM)
        self.assertIn("食物", POLICY_SYSTEM)
        self.assertIn("mine_down(target_y=32", POLICY_SYSTEM)

    def test_teacher_valid_single_request(self):
        teacher = FakeTeacher([VALID])
        policy = TeacherPolicy(teacher=teacher)
        self.assertEqual(policy.decide({"step": 0})["skill"], "gather_block")
        self.assertEqual(len(teacher.calls), 1)
        self.assertEqual(teacher.calls[0][0], "deepseek-flash")
        self.assertFalse(teacher.calls[0][3]["thinking"])
        self.assertEqual(teacher.calls[0][3]["max_tokens"], 256)
        self.assertLess(len(POLICY_SYSTEM), 700)

    def test_one_json_repair_then_success(self):
        teacher = FakeTeacher([{"skill": "unknown", "args": {}}, VALID])
        policy = TeacherPolicy(teacher=teacher)
        self.assertEqual(policy.decide({"recent_steps": []}), VALID)
        self.assertEqual(len(teacher.calls), 2)
        self.assertEqual(len(teacher.calls[1][3]["messages"]), 4)

    def test_invalid_twice_falls_back_and_stuck_injection(self):
        teacher = FakeTeacher([{}, {}])
        policy = TeacherPolicy(teacher=teacher)
        steps = [{"skill": "gather_block", "ok": False, "error": "blocked"}] * 3
        decision = policy.decide({"step": 4, "recent_steps": steps})
        self.assertEqual(decision["skill"], "scan_surroundings")
        self.assertEqual(len(teacher.calls), 2)
        self.assertIn("连续3次", teacher.calls[0][2]["stuck_warning"])
        self.assertIsNotNone(policy.last_error)

    def test_teacher_invalid_json_exception_repairs_once(self):
        teacher = FakeTeacher([TeacherInvalidJson(), VALID])
        policy = TeacherPolicy(teacher=teacher)
        self.assertEqual(policy.decide({"step": 1}), VALID)
        self.assertEqual(len(teacher.calls), 2)

    def test_transport_failure_falls_back_without_double_charge(self):
        teacher = FakeTeacher([RuntimeError("network")])
        decision = TeacherPolicy(teacher=teacher).decide({"step": 1})
        self.assertEqual(decision["skill"], "scan_surroundings")
        self.assertEqual(len(teacher.calls), 1)

    def test_local_policy_unconfigured_and_valid(self):
        self.assertEqual(LocalPolicy().decide({})["skill"], "scan_surroundings")
        self.assertEqual(LocalPolicy(infer=lambda system, state: json.dumps(VALID)).decide({}),
                         VALID)


class TestRecorder(unittest.TestCase):
    def test_observability_callbacks_preserve_decision_even_on_write_failure(self):
        class BrokenRecorder:
            def log_event(self, kind, **fields):
                raise OSError("disk_unavailable")
        class Policy:
            last_error = None
            def decide(self, state):
                return VALID
        recorder = BrokenRecorder()
        decision = record_policy_decision(recorder, 7, Policy(), {"step": 7})
        self.assertEqual(decision, VALID)
        result = record_skill_dispatch(recorder, 7,
                                       lambda d, raw, compact: {"ok": True},
                                       decision, {}, {})
        self.assertEqual(result, {"ok": True})

    def test_append_jsonl_and_error_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = DistillRecorder("b1-smoke", runs_root=temp)
            first = recorder.log_step(
                step_idx=0, compact_state={"player": {}},
                raw_model_output=json.dumps(VALID), parsed_decision=VALID,
                skill_result={"ok": False, "error": "blocked"},
                advancements_before={"minecraft:story/mine_stone"},
                advancements_after={"minecraft:story/mine_stone"},
            )
            second = recorder.log_step(
                step_idx=1, compact_state={"step": 1},
                raw_model_output="Bearer " + "synthetic_" * 5,
                parsed_decision=VALID, skill_result={"ok": True, "error": None},
                advancements_before={"minecraft:story/mine_stone"},
                advancements_after={"minecraft:story/mine_stone", "minecraft:story/smelt_iron"},
                reflex_events=[{"kind": "eat", "ok": True}],
            )
            lines = [json.loads(x) for x in Path(recorder.path).read_text().splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertFalse(first["recovered_from_error"])
            self.assertTrue(second["recovered_from_error"])
            self.assertEqual(second["advancement_gained"], ["minecraft:story/smelt_iron"])
            self.assertEqual(set(lines[-1]), {
                "step_idx", "timestamp", "prompt_version", "compact_state",
                "raw_model_output", "parsed_decision", "skill_result",
                "advancements_before", "advancements_after", "advancement_gained",
                "reflex_events", "recovered_from_error",
            })
            self.assertNotIn("synthetic_" * 5, str(lines))

    def test_reject_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                DistillRecorder("../../escapes", runs_root=temp)


if __name__ == "__main__":
    unittest.main()
