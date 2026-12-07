"""Bounded death recovery metadata and the teacher's recovery-call adapter."""
from __future__ import annotations
import json
import math
import time

from .policy import POLICY_SYSTEM, TeacherPolicy
from .schema import parse_skill_call
from .reflex import hostile_entities, night_unarmed_unarmored

RECOVERY_PROMPT = (
    "\n参数约束：gather_block必须提供block_types数组和count整数（例："
    '{"skill":"gather_block","reason":"采木","args":{"block_types":["oak_log"],"count":3}}）。'
    "craft_chain必须给item；smelt_item必须给input_item和count；"
    "目标位置只写在支持pos的技能中。"
    "\n若last_death存在且recoverable为true，可选择"
    '{"skill":"interact_world","args":{"action":"recover_corpse","pos":[x,y,z]},'
    '"reason":"安全跑尸拾回物资"}；若危险或太远可直接重新发展。'
    '夜晚没有剑/斧和护甲时不要战斗；附近有敌怪时不要裸奔跑尸，先撤离或等天亮。'
)

def normalize_last_death(value, *, now=None, collected=False,
                         submerged_at_death=False):
    """Only advertise corpse recovery within the actual five-minute window."""
    if not isinstance(value, dict) or collected:
        return None
    pos = value.get("dropped_items_at") or value.get("pos")
    t = value.get("t")
    if (not isinstance(pos, list) or len(pos) != 3
            or not all(type(x) in (float, int) and math.isfinite(x) for x in pos)
            or type(t) not in (int, float)):
        return None
    age = max(0., (time.time() if now is None else now) - t / 1000.)
    if age >= 300:
        return None
    cause = str(value.get("cause") or "").lower()
    recoverable = not any(k in cause for k in
                          ("drowned", "drowning", "lava", "void",
                           "fell out of the world", "out of the world"))
    if pos[1] <= 61 and submerged_at_death:
        recoverable = False
    return {"pos": value.get("pos") or pos, "dropped_items_at": pos,
            "cause": value.get("cause"), "age_s": round(age, 1),
            "recoverable": recoverable}


def _valid_recovery(value, state):
    if not isinstance(value, dict) or value.get("skill") != "interact_world":
        return False
    args, death = value.get("args"), state.get("last_death")
    if (night_unarmed_unarmored(state) and hostile_entities(state, 16)):
        return False
    return (isinstance(args, dict) and args.get("action") == "recover_corpse"
            and isinstance(value.get("reason"), str)
            and isinstance(death, dict) and death.get("recoverable") is True
            and isinstance(args.get("pos"), list) and len(args["pos"]) == 3
            and all(type(x) in (float, int) and math.isfinite(x) for x in args["pos"])
            and math.dist(args["pos"], death["dropped_items_at"]) <= 3)


class DeathAwareTeacherPolicy(TeacherPolicy):
    """B4 local adapter for the B1/B2 contract gap without editing their files."""

    def _ask(self, state, messages=None):
        if messages is not None:
            messages = [dict(m) for m in messages]
            if messages and messages[0].get("role") == "system":
                messages[0]["content"] = POLICY_SYSTEM + RECOVERY_PROMPT
        try:
            value, usage = self.teacher.ask(
                self.model, POLICY_SYSTEM + RECOVERY_PROMPT, state,
                max_tokens=self.max_tokens, thinking=False, messages=messages)
        except Exception as exc:
            raw = getattr(exc, "raw_model_output", None) or getattr(exc, "raw", None)
            self.last_raw_model_output = str(raw if raw is not None else exc)[:4000]
            raise
        self.last_usage = usage if isinstance(usage, dict) else {}
        self.last_raw_model_output = (value if isinstance(value, str) else
            json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str))
        try:
            candidate = json.loads(value) if isinstance(value, str) else value
        except (ValueError, TypeError):
            candidate = None
        if _valid_recovery(candidate, state):
            return candidate, None
        if (isinstance(candidate, dict) and candidate.get("skill") == "interact_world"
                and isinstance(candidate.get("args"), dict)
                and candidate["args"].get("action") == "recover_corpse"):
            # Schema admission alone must not authorize unsafe or expired
            # recovery. Keep the original B4 state-dependent guard.
            return None, "corpse_unrecoverable_or_expired"
        # B4 repairs a single unambiguous, bounded omission without hiding raw
        # model output. B1's strict validator remains unmodified.
        if isinstance(candidate, dict) and candidate.get("skill") in {"gather_block", "smelt_item"}:
            args = candidate.get("args")
            if isinstance(args, dict) and "count" not in args:
                candidate = {**candidate, "args": {**args, "count": 1}}
                decision, error = parse_skill_call(candidate)
                if error is None:
                    return decision, None
        return parse_skill_call(value)

