"""Minimal single-call V4 policy; no multi-role state machine or Flash approval."""
from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Any, Callable

from .schema import SAFE_FALLBACK, detect_stuck_warning, parse_skill_call

PROMPT_VERSION = "agent-v4.21-sealed-development"
POLICY_SYSTEM = (
    '只输出JSON:{"reason":"理由","skill":"技能名","args":{}}。'
    '8技能:gather_block,craft_chain,smelt_item,mine_down,explore_move,combat_engage,interact_world,scan_surroundings。'
    '保命优先：水域受困用explore_move(up)，着火溺水先脱险，苦力怕只撤不战；夜间无甲无武器不战。'
    '白天先备石镐石斧、≥6原木或≥16木板、≥4份食物；不主动采挖或熔炼铜矿。'
    '基地：白天安全开阔地且有≥60建材时interact_world(action=setup_shelter)，'
    '5x5x3蓝图分批施工，home_complete=false白天续建；按缺口补门和设施。'
    '黄昏day_phase=dusk:有安全床则回家sleep，缺家或未封闭则紧急地洞避险；'
    '夜间优先在安全封闭区按night_activity采集/加工，不主动出洞；地下出现紧急危险时允许脱险，天亮适时返程。'
    '回家先到home_approach_pos门外；'
    '地标传x,y,z；progress未到达；返程用explore_move(direction=resume)恢复navigation。'
    '补炉箱床火把、store_chest存货；按access安全开路/探矿/换址；优先干地；'
    'terrain判地表/地下/未知，mobility判受困；受困先局部脱困并恢复原任务，返程优先已知入口，不用固定Y。'
    '矿道优先靠近基地，mine_down(target_y=32,steps=6)下阶梯，原路返家。'
)
REPAIR_PROMPT = "上一条调用不合法。只回复一个符合要求的JSON对象；不要重复原错误。问题："


def _fallback(reason: str | None = None, cause: str | None = None) -> dict:
    result = {**SAFE_FALLBACK, "args": dict(SAFE_FALLBACK["args"])}
    if reason:
        result["reason"] = reason[:180]
    result["fallback"] = True
    result["fallback_reason"] = str(cause or reason or "invalid_model_output")[:180]
    return result


def _prepare_state(state: dict) -> dict:
    state = dict(state) if isinstance(state, dict) else {}
    if not state.get("stuck_warning"):
        warning = detect_stuck_warning(state.get("recent_steps"),night=(state.get("player") or {}).get("night_activity"))
        if warning:
            state["stuck_warning"] = warning
    return state


class BasePolicy(ABC):
    prompt_version = PROMPT_VERSION

    def __init__(self):
        self.last_raw_model_output: str | None = None
        self.last_usage: dict = {}
        self.last_error: str | None = None
        self.last_stuck_warning: str | None = None

    @abstractmethod
    def decide(self, compact_state: dict) -> dict:
        """Return exactly one validated SkillCall; errors must not stop the loop."""

    def close(self):
        pass


class TeacherPolicy(BasePolicy):
    """Wrap the existing, non-thinking DeepSeek/QoderGateway call implementation.

    Existing DeepSeek.ask parses JSON before returning. last_raw_model_output
    therefore preserves its returned JSON serialization, not original wire bytes.
    """

    def __init__(self, teacher=None, *, model: str = "deepseek-flash",
                 provider: str = "qoder", model_root: str | Path = "/root/lsm-workspace/minecraft-model",
                 max_tokens: int = 256):
        super().__init__()
        self._owns_teacher = teacher is None
        if teacher is None:
            if provider == "local-qwen":
                from .local_qwen import LocalQwenTeacher, MODEL_ID
                teacher = LocalQwenTeacher()
                teacher.check_ready()
                model = MODEL_ID
            else:
                # Both python -m harness.agent_v4 and unittest -t harness are supported.
                try:
                    from shared.core import open_teacher
                except ImportError:
                    from harness.shared.core import open_teacher
                teacher = open_teacher(Path(model_root), provider=provider)
        self.teacher = teacher
        self.model = model
        self.max_tokens = min(256, max(1, int(max_tokens)))

    def _ask(self, state, messages=None):
        try:
            value, usage = self.teacher.ask(
                self.model, POLICY_SYSTEM, state, max_tokens=self.max_tokens,
                thinking=False, messages=messages,
            )
        except Exception as exc:
            raw = getattr(exc, "raw_model_output", None) or getattr(exc, "raw", None)
            self.last_raw_model_output = str(raw if raw is not None else exc)[:4000]
            raise
        self.last_usage = usage if isinstance(usage, dict) else {}
        self.last_raw_model_output = (
            value if isinstance(value, str) else
            json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
        )
        return parse_skill_call(value)

    def decide(self, compact_state: dict) -> dict:
        self.last_error = None
        self.last_usage = {}
        self.last_raw_model_output = None
        state = _prepare_state(compact_state)
        self.last_stuck_warning = state.get("stuck_warning")
        try:
            decision, error = self._ask(state)
            if error is None:
                return decision
        except Exception as exc:
            # Gateway failures must be visible for later audit, never fatal.
            error = f"teacher_call_failed:{type(exc).__name__}"
            if getattr(exc, "code", None) not in {
                "teacher_invalid_json", "teacher_not_object", "teacher_output_truncated",
                "teacher_empty_response",
            }:
                self.last_error = error
                return _fallback("教师模型暂时不可用；先安全扫描周边", error)
        # Exactly one short repair call for invalid model JSON / parameters.
        previous = self.last_raw_model_output or "{}"
        messages = [
            {"role": "system", "content": POLICY_SYSTEM},
            {"role": "user", "content": json.dumps(state, ensure_ascii=False, separators=(",", ":"))},
            {"role": "assistant", "content": previous[:600]},
            {"role": "user", "content": REPAIR_PROMPT + error[:160]},
        ]
        try:
            decision, error2 = self._ask(state, messages=messages)
            self.last_raw_model_output = "FIRST: " + previous[:2000] + "\nREPAIR: " + str(self.last_raw_model_output)[:2000]
            if error2 is None:
                return decision
            self.last_error = "repair_invalid:" + error2
        except Exception as exc:
            self.last_raw_model_output = "FIRST: " + previous[:2000] + "\nREPAIR_ERROR: " + str(self.last_raw_model_output)[:2000]
            self.last_error = f"repair_call_failed:{type(exc).__name__}"
        return _fallback("教师输出两次不合法；改为刷新周围资源与安全状态", self.last_error)

    def close(self):
        if self._owns_teacher and hasattr(self.teacher, "close"):
            self.teacher.close()


class LocalPolicy(BasePolicy):
    """Backend hook for Track A's offline model; no inference stack hardwired."""

    def __init__(self, infer: Callable[[str, dict], Any] | None = None):
        super().__init__()
        self.infer = infer

    def decide(self, compact_state: dict) -> dict:
        state = _prepare_state(compact_state)
        self.last_stuck_warning = state.get("stuck_warning")
        self.last_error = None
        self.last_usage = {}
        self.last_raw_model_output = None
        if self.infer is None:
            self.last_error = "local_backend_unconfigured"
            return _fallback("本地模型尚未加载；先获取可见环境", self.last_error)
        try:
            value = self.infer(POLICY_SYSTEM, state)
            self.last_raw_model_output = (value if isinstance(value, str) else
                                          json.dumps(value, ensure_ascii=False, default=str))
            decision, error = parse_skill_call(value)
            if error is None:
                return decision
            self.last_error = error
        except Exception as exc:
            self.last_error = f"local_inference_failed:{type(exc).__name__}"
        return _fallback("本地推理输出无效；先扫描周围环境", self.last_error)
