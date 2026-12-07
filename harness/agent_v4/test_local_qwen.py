"""Offline tests for Qwen transport and V4 policy selection (no GPU or game)."""
from __future__ import annotations

import json
import inspect
import unittest
from unittest.mock import MagicMock, patch

from agent_v4.local_qwen import LocalQwenTeacher, MODEL_ID, local_endpoint
from agent_v4.local_qwen_server import validate_request
from agent_v4.policy import TeacherPolicy
from shared.core import ServiceError


class LocalQwenTests(unittest.TestCase):
    def test_provider_does_not_change_default(self):
        self.assertEqual(inspect.signature(TeacherPolicy).parameters["provider"].default,
                         "qoder")
        with patch("agent_v4.local_qwen.LocalQwenTeacher") as factory:
            policy = TeacherPolicy(provider="local-qwen")
            self.assertEqual(policy.model, MODEL_ID)
            self.assertIs(policy.teacher, factory.return_value)
            factory.return_value.check_ready.assert_called_once()
            policy.close()
            factory.return_value.close.assert_called_once()

    def test_transport_keeps_system_state_and_no_deepseek_thinking(self):
        teacher = LocalQwenTeacher()
        response = MagicMock()
        response.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                "reason": "安全观察", "skill": "scan_surroundings", "args": {}})}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 14},
        }
        with patch.object(teacher.session, "post", return_value=response) as send:
            decision, usage = teacher.ask(MODEL_ID, "system", {"player": {"health": 20}})
        self.assertEqual(decision["skill"], "scan_surroundings")
        self.assertEqual(usage["prompt_tokens"], 20)
        payload = send.call_args.kwargs["json"]
        self.assertEqual(payload["model"], MODEL_ID)
        self.assertEqual(payload["temperature"], 0)
        self.assertNotIn("thinking", payload)
        self.assertTrue(payload["messages"][0]["content"].startswith("system"))
        self.assertIn("explore_move", payload["messages"][0]["content"])
        self.assertEqual(json.loads(payload["messages"][1]["content"])["player"]["health"], 20)
        teacher.close()

    def test_broken_json_preserves_raw_for_one_policy_repair(self):
        teacher = LocalQwenTeacher()
        response = MagicMock()
        response.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": "not JSON"}}],
        }
        with patch.object(teacher.session, "post", return_value=response):
            with self.assertRaises(ServiceError) as failure:
                teacher.ask(MODEL_ID, "system", {})
        self.assertEqual(failure.exception.code, "teacher_invalid_json")
        self.assertEqual(failure.exception.raw_model_output, "not JSON")
        teacher.close()

    def test_loopback_only(self):
        with patch.dict("os.environ", {"MC_LOCAL_QWEN_URL": "https://example.org/v1/chat/completions"}):
            with self.assertRaises(ValueError):
                local_endpoint()

    def test_ready_check_rejects_wrong_model(self):
        teacher = LocalQwenTeacher()
        response = MagicMock()
        response.json.return_value = {"ready": True, "model": "not-qwen"}
        with patch.object(teacher.session, "get", return_value=response):
            with self.assertRaises(ServiceError) as error:
                teacher.check_ready()
        self.assertEqual(error.exception.code, "local_qwen_wrong_model")
        teacher.close()

    def test_server_input_validation(self):
        messages = [{"role": "system", "content": "only JSON"}]
        self.assertEqual(validate_request({"model": MODEL_ID, "messages": messages,
                                           "max_tokens": 128}, max_new_tokens=256),
                         (messages, 128))
        with self.assertRaises(ValueError):
            validate_request({"model": MODEL_ID, "messages": messages,
                              "max_tokens": 300}, max_new_tokens=256)
        with self.assertRaises(ValueError):
            validate_request({"model": MODEL_ID, "messages": messages,
                              "stream": True}, max_new_tokens=256)


if __name__ == "__main__":
    unittest.main()
