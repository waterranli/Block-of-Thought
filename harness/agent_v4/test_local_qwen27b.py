import json
import unittest
from unittest.mock import MagicMock, patch
from agent_v4.local_qwen import LocalQwen27BTeacher, MODEL_27B_ID, QWEN27_FORMAT_HINT
from agent_v4.policy_v5 import V5TeacherPolicy
from shared.core import ServiceError

class LocalQwen27BTests(unittest.TestCase):
    def test_readiness_checks_exact_model_and_quant(self):
        t = LocalQwen27BTeacher()
        health = MagicMock()
        health.json.return_value = {"status":"ok"}
        models = MagicMock()
        entry = {"id":MODEL_27B_ID,"meta":{"ftype":"Q8_0","n_params":27320697856}}
        models.json.return_value = {"data":[entry]}
        with patch.object(t.session,"get",side_effect=[health,models]):
            t.check_ready()
        entry["meta"]["ftype"] = "Q4_K_M"
        with patch.object(t.session,"get",side_effect=[health,models]):
            with self.assertRaises(ServiceError):
                t.check_ready()
        t.close()

    def test_preserves_plan_memory_and_explicit_cache(self):
        t = LocalQwen27BTeacher()
        val = {"thought":"收集木材","plan":["木器"],"memory":["靠近树"],"skill":"scan_surroundings","args":{}}
        response=MagicMock()
        response.json.return_value={"choices":[{"finish_reason":"stop","message":{"content":json.dumps(val)}}]}
        with patch.object(t,"_post",return_value=response) as post:
            got,_=t.ask(MODEL_27B_ID,"system",{})
        self.assertEqual(got,val)
        payload=post.call_args.args[0]
        self.assertEqual(payload["messages"][0]["content"],"system"+QWEN27_FORMAT_HINT)
        self.assertTrue(payload["cache_prompt"])
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(payload["response_format"],{"type":"json_object"})
        t.close()

    def test_policy_limits_and_provider_identity(self):
        with patch("agent_v4.local_qwen.LocalQwen27BTeacher") as factory:
            p=V5TeacherPolicy(provider="local-qwen27b")
        self.assertEqual(p.model,MODEL_27B_ID)
        self.assertEqual(p.max_tokens,512)
        self.assertEqual(p.history_turns,8)
        self.assertTrue(p.local_qwen)
        factory.return_value.check_ready.assert_called_once()
        p.close()

    def test_temperature_override_and_top_p(self):
        t = LocalQwen27BTeacher()
        val = {"thought": "探路", "plan": [], "memory": [], "skill": "scan_surroundings", "args": {}}
        response = MagicMock()
        response.json.return_value = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(val)}}]}
        with patch.object(t, "_post", return_value=response) as post:
            t.ask(MODEL_27B_ID, "system", {}, temperature=0.75)
        payload = post.call_args.args[0]
        self.assertEqual(payload["temperature"], 0.75)
        self.assertEqual(payload["top_p"], 0.9)
        t.close()

    def test_adaptive_temperature_and_llm_retry_on_repeated_failure(self):
        same = {"thought": "retry", "skill": "interact_world", "args": {"action": "use_block", "pos": [1, 64, 1]}}
        alt = {"thought": "change", "skill": "explore_move", "args": {"direction": "west", "distance": 12}}
        calls = []
        class _SmartTeacher:
            supports_temperature = True
            def ask(self, model, system, obs, **kw):
                calls.append(kw.get("temperature"))
                # On the high-temp retry (0.8), switch to alt
                if kw.get("temperature") == 0.8:
                    return alt, {}
                return same, {}
        pol = V5TeacherPolicy(teacher=_SmartTeacher(), provider="local-qwen27b", history_turns=4)
        st = {"step": 0, "player": {"pos": [0, 64, 0], "underground": False}}
        fail = {"ok": False, "error": "blocked_or_unreachable", "progress": {}}
        # Step 0: default temp None
        d0 = pol.decide(st)
        self.assertEqual(d0["skill"], "interact_world")
        self.assertIsNone(calls[-1])
        pol.on_step_result(d0, fail)
        # Step 1: 1 failure -> temp 0.55
        st["step"] = 1
        d1 = pol.decide(st)
        self.assertEqual(calls[-1], 0.55)
        pol.on_step_result(d1, fail)
        # Step 2: 2 failures -> temp 0.75 + intercepted retry at 0.8 -> returns alt!
        st["step"] = 2
        d2 = pol.decide(st)
        self.assertEqual(d2["skill"], "explore_move")
        self.assertEqual(calls[-2:], [0.75, 0.8])

    def test_alternating_repeat_loop_is_caught_by_recent_failed_sigs(self):
        same = json.dumps({"thought": "use", "skill": "interact_world", "args": {"action": "use_block", "pos": [1, 64, 1]}})
        class _StubbornTeacher:
            def ask(self, *a, **k):
                return same, {}
        pol = V5TeacherPolicy(teacher=_StubbornTeacher(), provider="local-qwen27b", history_turns=4)
        st = {"step": 0, "player": {"pos": [0, 64, 0], "underground": False}}
        fail = {"ok": False, "error": "blocked_or_unreachable", "progress": {}}
        for i in range(3):
            st["step"] = i
            d = pol.decide(st)
            pol.on_step_result(d, fail)
        # 4th call trips circuit breaker -> explore_move
        st["step"] = 3
        d3 = pol.decide(st)
        self.assertEqual(d3["skill"], "explore_move")
        pol.on_step_result(d3, fail)
        # 5th call: model tries interact_world again -> fails once -> recent_failed_sigs reaches 3 -> immediately broken on step 5!
        st["step"] = 4
        d4 = pol.decide(st)
        pol.on_step_result(d4, fail)
        st["step"] = 5
        d5 = pol.decide(st)
        self.assertEqual(d5["skill"], "explore_move")

    def test_coarse_sig_breaks_coordinate_counting_dig_loop(self):
        calls = []
        class _CoordDriftTeacher:
            supports_temperature = True
            def ask(self, model, system, obs, **kw):
                calls.append(kw.get("temperature"))
                if kw.get("temperature") == 0.8:
                    return {"thought": "move", "skill": "explore_move", "args": {"direction": "north", "distance": 12}}, {}
                step = obs.get("step", 0)
                return {"thought": "dig", "skill": "interact_world", "args": {"action": "dig", "pos": [9 + step, 59, -27 - step]}}, {}
        pol = V5TeacherPolicy(teacher=_CoordDriftTeacher(), provider="local-qwen27b", history_turns=4)
        st = {"step": 0, "player": {"pos": [8.5, 59, -19.5], "underground": False}}
        fail = {"ok": False, "error": "blocked_or_unreachable", "progress": {}}
        for i in range(3):
            st["step"] = i
            d = pol.decide(st)
            self.assertEqual(d["skill"], "interact_world")
            pol.on_step_result(d, fail)
        # 4th step with yet another shifted dig pos -> coarse_n=3 triggers LLM retry at 0.8 -> switches to explore_move!
        st["step"] = 3
        d3 = pol.decide(st)
        self.assertEqual(d3["skill"], "explore_move")
        self.assertEqual(calls[-1], 0.8)

    def test_runtime_hint_hot_injection_and_ttl_auto_clear(self):
        import os, tempfile
        seen = []
        class _CapTeacher:
            def ask(self, model, system, obs, **kw):
                seen.append(kw["messages"][-1]["content"])
                return {"thought": "ok", "skill": "scan_surroundings", "args": {"block_types": ["iron_ore"], "radius": 16}}, {}
        pol = V5TeacherPolicy(teacher=_CapTeacher(), provider="local-qwen27b", history_turns=2)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write(json.dumps({"hint": "停止原地挖石，向北探索找铁矿", "ttl": 2}, ensure_ascii=False))
            hint_path = tf.name
        try:
            with patch.dict(os.environ, {"MC_RUNTIME_HINT_FILE": hint_path}):
                pol.decide({"step": 0, "player": {"pos": [0, 64, 0]}})
                pol.decide({"step": 1, "player": {"pos": [0, 64, 0]}})
                pol.decide({"step": 2, "player": {"pos": [0, 64, 0]}})
            self.assertIn("停止原地挖石，向北探索找铁矿", seen[0])
            self.assertIn("停止原地挖石，向北探索找铁矿", seen[1])
            self.assertNotIn("停止原地挖石", seen[2])
        finally:
            os.unlink(hint_path)

    def test_ping_pong_two_cycle_ok_true_loop_is_broken(self):
        a = {"thought": "gather", "skill": "gather_block", "args": {"block_types": ["birch_log"], "count": 4, "radius": 24}}
        b = {"thought": "up", "skill": "explore_move", "args": {"direction": "up", "steps": 12}}
        c = {"thought": "break", "skill": "explore_move", "args": {"direction": "east", "distance": 20}}
        class _PingPongTeacher:
            supports_temperature = True
            def __init__(self):
                self.n = 0
            def ask(self, model, system, obs, **kw):
                if kw.get("temperature") == 0.8:
                    return c, {}
                out = a if self.n % 2 == 0 else b
                self.n += 1
                return out, {}
        pol = V5TeacherPolicy(teacher=_PingPongTeacher(), provider="local-qwen27b", history_turns=4)
        st = {"step": 0, "player": {"pos": [211, 64, -6385], "underground": False}}
        partial_ok = {"ok": True, "progress": {"status": "partial", "gained": {}}}
        for i in range(4):
            st["step"] = i
            d = pol.decide(st)
            pol.on_step_result(d, partial_ok)
        # 5th step would repeat A-B-A-B-A -> intercepted at temp=0.8 -> breaks out to C!
        st["step"] = 4
        d4 = pol.decide(st)
        self.assertEqual(d4["skill"], "explore_move")
        self.assertEqual(d4["args"]["direction"], "east")

if __name__=="__main__":
    unittest.main()
