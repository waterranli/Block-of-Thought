"""Frozen V4 contracts shared by the policy, observation builder and skills.

Validation returns a short, actionable error string (or None on success).
Incoming model output is never trusted and should not raise from validators.
"""
from __future__ import annotations

import json
import math
from typing import Any

SKILL_NAMES = frozenset({
    "gather_block", "craft_chain", "smelt_item", "mine_down",
    "explore_move", "combat_engage", "interact_world", "scan_surroundings",
})
ALLOWED_SKILLS = SKILL_NAMES
SKILL_WHITELIST = SKILL_NAMES
CANONICAL_ERRORS = frozenset({
    "blocked_or_unreachable", "missing_materials", "need_better_tool",
    "hazard_detected", "interrupted_by_danger", "invalid_args",
    "timeout", "action_unverified",
})


def normalize_error(raw_error: str | None) -> tuple[str | None, str | None]:
    """Use a compact learning target while preserving the exact diagnostic."""
    if raw_error is None:
        return None, None
    raw = str(raw_error).strip()
    if not raw:
        return "action_unverified", raw
    if raw in CANONICAL_ERRORS:
        return raw, None
    key = raw.lower()
    if any(x in key for x in ("timeout", "timed_out", "deadline")):
        code = "timeout"
    elif any(x in key for x in ("danger", "interrupt", "reflex", "low_health",
                               "flee", "retreat", "under_attack")):
        code = "interrupted_by_danger"
    elif any(x in key for x in ("water", "lava", "hazard", "drown", "unsafe",
                               "submerged", "unsupported_ore_path")):
        code = "hazard_detected"
    elif any(x in key for x in ("pickaxe", "better_tool", "tool_tier", "need_tool",
                               "no_suitable_tool", "wrong_tool")):
        code = "need_better_tool"
    elif any(x in key for x in ("missing", "deficit", "not_in_inventory",
                               "insufficient", "no_fuel", "no_food")):
        code = "missing_materials"
    elif any(x in key for x in ("invalid", "unknown_position", "unknown_direction",
                               "unknown_action", "unknown_mode", "bad_arg")):
        code = "invalid_args"
    elif any(x in key for x in ("blocked", "unreachable", "not_visible", "path",
                               "out_of_reach", "no_such_entity", "not_found",
                               "vertical_only", "too_far", "no_visible",
                               "occupied", "no_target", "not_accessible")):
        code = "blocked_or_unreachable"
    else:
        code = "action_unverified"
    return code, raw

SAFE_FALLBACK = {"reason": "输出无效或服务暂不可用，先刷新周围环境", "skill": "scan_surroundings",
                 "args": {"block_types": ["oak_log", "stone"], "radius": 32}}


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _integer(value: Any, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def _item(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 100 and all(
        x.isalnum() or x in "_:-." for x in value
    )


def _item_list(value: Any) -> bool:
    return isinstance(value, list) and 0 < len(value) <= 32 and all(_item(x) for x in value)


def _pos(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(_number(x) for x in value)


def validate_skill_call(value: Any) -> str | None:
    if not isinstance(value, dict):
        return "SkillCall 必须是 JSON 对象"
    skill = value.get("skill")
    if not isinstance(skill, str) or skill not in SKILL_NAMES:
        return f"未知 skill：{skill!r}，允许：{', '.join(sorted(SKILL_NAMES))}"
    if not isinstance(value.get("reason"), str) or not 0 < len(value["reason"]) <= 120:
        return "reason 必须是 1..120 字符的字符串"
    args = value.get("args")
    if not isinstance(args, dict) or len(args) > 12:
        return "args 必须是至多 12 项的对象"
    if skill in {"gather_block", "scan_surroundings"}:
        if not _item_list(args.get("block_types")):
            return f"{skill}.block_types 必须是非空方块名称数组"
        if "radius" in args and not _integer(args["radius"], 1, 128):
            return "radius 必须在 1..128 之间"
    if skill == "gather_block" and not _integer(args.get("count"), 1, 64):
        return "gather_block.count 必须在 1..64 之间"
    if skill in {"craft_chain", "smelt_item"}:
        name = args.get("item" if skill == "craft_chain" else "input_item")
        if not _item(name):
            return f"{skill} 必须提供有效物品名称"
        if not _integer(args.get("count", 1), 1, 64):
            return f"{skill}.count 必须在 1..64 之间"
    if skill == "smelt_item" and args.get("fuel_item") is not None and not _item(args["fuel_item"]):
        return "smelt_item.fuel_item 必须为物品名称或 null"
    if skill == "mine_down":
        if not _integer(args.get("target_y"), -64, 320):
            return "mine_down.target_y 必须在 -64..320 之间"
        if not _integer(args.get("steps", 10), 1, 64):
            return "mine_down.steps 必须在 1..64 之间"
    if skill == "explore_move":
        has_xy = _number(args.get("x")) and _number(args.get("z"))
        direction = args.get("direction")
        has_dir = isinstance(direction, str) and direction in {
            "north", "south", "east", "west", "random", "up", "resume"
        }
        if not (has_xy or has_dir):
            return "explore_move 需要 x/z 坐标或 direction"
        if "y" in args and (not has_xy or not _number(args["y"]) or not -64 <= args["y"] <= 320):
            return "explore_move.y 必须与 x/z 同时提供且在 -64..320 之间"
        if "distance" in args and not _number(args["distance"]):
            return "explore_move.distance 必须为数字"
        if "distance" in args and not 0 < args["distance"] <= 128:
            return "explore_move.distance 必须在 (0,128] 之间"
        if "steps" in args and not _integer(args["steps"], 1, 64):
            return "explore_move.steps 必须在 1..64 之间"
    if skill == "combat_engage":
        mode = args.get("mode", "attack")
        if not isinstance(mode, str) or mode not in {"attack", "flee"}:
            return "combat_engage.mode 只能是 attack 或 flee"
        if args.get("entity_id") is not None and not _integer(args["entity_id"], 0, 2**31 - 1):
            return "combat_engage.entity_id 必须为非负整数或 null"
        if args.get("target_type") is not None and not _item(args["target_type"]):
            return "combat_engage.target_type 必须为实体名称或 null"
    if skill == "interact_world":
        if args.get("action") not in {"place", "dig", "wait", "use_block", "use_item", "loot_chest",
                                      "sleep", "setup_shelter", "store_chest",
                                      "clear_passage", "pillar_up", "recover_corpse"}:
            return "carve_shelter 已禁用；优先沿主矿道过夜" if args.get("action")=="carve_shelter" else "interact_world.action 无效"
        if args.get("action") == "setup_shelter" and "prefer_emergency" in args and type(args["prefer_emergency"]) is not bool:
            return "setup_shelter.prefer_emergency 必须是布尔值"
        if args.get("action") == "clear_passage":
            if args.get("direction") is not None and args["direction"] not in {"north","south","east","west"}:
                return "interact_world.direction 无效"
            if args["action"]=="clear_passage" and not _integer(args.get("steps",1),1,4):
                return "interact_world.steps 必须在 1..4 之间"
        if args.get("action")=="clear_passage" and args.get("direction") is None:
            return "clear_passage 需要 direction"
        if args.get("action")=="pillar_up" and not _integer(args.get("height",2),2,6):
            return "interact_world.height 必须在 2..6 之间"
        if "seal" in args:
            return "interact_world.seal 已禁用"
        if args.get("seconds") is not None and not _integer(args["seconds"], 1, 30):
            return "interact_world.seconds 必须在 1..30 之间"
        if args.get("pos") is not None and not _pos(args["pos"]):
            return "interact_world.pos 必须是 [x,y,z] 或 null"
        if args.get("entity_id") is not None and not _integer(args["entity_id"], 0, 2**31 - 1):
            return "interact_world.entity_id 无效"
        if args.get("item") is not None and not _item(args["item"]):
            return "interact_world.item 无效"
    return None


def validate_skill_result(value: Any) -> str | None:
    if not isinstance(value, dict):
        return "SkillResult 必须是对象"
    if type(value.get("ok")) is not bool:
        return "SkillResult.ok 必须是布尔值"
    if not isinstance(value.get("skill"), str) or value["skill"] not in SKILL_NAMES:
        return "SkillResult.skill 不在允许列表中"
    if not isinstance(value.get("progress"), dict):
        return "SkillResult.progress 必须是对象"
    if value.get("error") is not None and not isinstance(value.get("error"), str):
        return "SkillResult.error 必须是字符串或 null"
    if not _integer(value.get("api_calls"), 0, 10**7):
        return "SkillResult.api_calls 必须是非负整数"
    if not _number(value.get("elapsed_s")) or value["elapsed_s"] < 0:
        return "SkillResult.elapsed_s 必须是非负数字"
    return None


def validate_reflex_event(value: Any) -> str | None:
    if not isinstance(value, dict):
        return "ReflexEvent 必须是对象"
    kind = value.get("kind") or value.get("type") or value.get("event")
    if not isinstance(kind, str) or not kind.strip():
        return "ReflexEvent 需要 kind/type/event 字符串"
    if "error" in value and value["error"] is not None and not isinstance(value["error"], str):
        return "ReflexEvent.error 必须是字符串或 null"
    return None


def validate_compact_state(value: Any) -> str | None:
    if not isinstance(value, dict):
        return "CompactState 必须是对象"
    if not _integer(value.get("step"), 0, 10**10):
        return "CompactState.step 必须是非负整数"
    player = value.get("player")
    if not isinstance(player, dict) or not _pos(player.get("pos")):
        return "CompactState.player.pos 必须是三维坐标"
    if not isinstance(player.get("dimension"), str):
        return "CompactState.player.dimension 必须是字符串"
    if not isinstance(value.get("inventory"), dict):
        return "CompactState.inventory 必须是物品数量对象"
    for key, count in value["inventory"].items():
        if not _item(key) or not _integer(count, 0, 2**31 - 1):
            return f"CompactState.inventory[{key!r}] 数量无效"
    nearby = value.get("nearby")
    if not isinstance(nearby, dict):
        return "CompactState.nearby 必须是对象"
    for key in ("blocks", "entities", "drops"):
        if key not in nearby or not isinstance(nearby[key], dict if key == "blocks" else list):
            return f"CompactState.nearby.{key} 类型不正确"
    if not isinstance(value.get("advancements"), dict):
        return "CompactState.advancements 必须是对象"
    if not isinstance(value.get("recent_steps"), list):
        return "CompactState.recent_steps 必须是数组"
    if not isinstance(value.get("reflex_alerts"), list):
        return "CompactState.reflex_alerts 必须是数组"
    if value.get("stuck_warning") is not None and not isinstance(value["stuck_warning"], str):
        return "CompactState.stuck_warning 必须是字符串或 null"
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return "CompactState 含无法 JSON 序列化的内容"
    return None


def _has_progress(progress: Any) -> bool:
    if isinstance(progress, dict):
        return any(_has_progress(v) for v in progress.values())
    if isinstance(progress, (list, tuple)):
        return any(_has_progress(v) for v in progress)
    if isinstance(progress, bool):
        return progress
    if _number(progress):
        return progress > 0
    return bool(progress)


def progress_checkpoint(raw: dict, advancement_ids) -> dict:
    """Tiny post-action position/score fingerprint for six-step stall checks."""
    raw = raw if isinstance(raw, dict) else {}
    player = raw.get("player") or {}
    inv = raw.get("inventory") or []
    if isinstance(inv, dict):
        inv = inv.get("items", inv)
    if isinstance(inv, dict):
        total = sum(n for n in inv.values() if type(n) is int and n > 0)
    else:
        total = sum(item.get("count", 0) for item in inv
                    if isinstance(item, dict) and type(item.get("count")) is int
                    and item["count"] > 0) if isinstance(inv, list) else 0
    return {"pos": player.get("pos"), "items": total,
            "advancements": len(advancement_ids or ())}


def detect_stuck_warning(recent_steps: Any, *, night=None) -> str | None:
    """Trigger on small-space/no-gain loops or three identical empty skills."""
    if not isinstance(recent_steps, list) or len(recent_steps) < 2:
        return None
    if night:
        if night.get("urgent"):return None
        mode=night.get("mode")
        if mode=="sealing":
            return "夜间封口尚未完成：继续setup_shelter核验实际进展；不要另挖或普通返程。"
        if mode=="seek":
            if night.get("home_candidate"):return "附近安全基地可达时优先回家；失败则就地封闭，勿长途移动。"
            if night.get("need_cover"):return "缺封堵材料：有限采集泥土或合成木板后再封闭。"
            return ("避险点失败，局部移动4～8格换址，必要时脱困；禁止重复下挖。"
                    if night.get("site_blocked") else "夜间优先setup_shelter；勿下挖代替封闭。")
        if mode in ("work","return","exit"):return None
    latest=next((row for row in reversed(recent_steps[-6:]) if isinstance(row,dict)
                 and (row.get("skill") or (row.get("parsed_decision") or {}).get("skill"))
                 != "scan_surroundings"),recent_steps[-1])
    if isinstance(latest,dict):
        res=latest.get("skill_result") if isinstance(latest.get("skill_result"),dict) else latest
        p=res.get("progress") or {}
        if (p.get("navigation_status") in ("deferred","interrupted","unknown") or
                p.get("detail") in ("wait_for_dawn","night_long_travel_forbidden") or
                res.get("error")=="interrupted_by_danger"):
            return None
    # A failed house build is not automatically a crater loop: returning
    # to a remembered house and abandoning an incomplete plot are different.
    construction=[]
    for row in recent_steps[-6:]:
        if not isinstance(row,dict):continue
        dec=row.get("parsed_decision") or row
        res=row.get("skill_result") or row
        if dec.get("skill")=="interact_world" and (dec.get("args") or {}).get("action")=="setup_shelter":
            construction.append(res)
    if len(construction)>=2 and all(
            (r.get("progress") or {}).get("detail") in
            ("return_main_shaft", "extend_main_shaft") for r in construction[-2:]):
        return ("停止重复setup_shelter：先explore_move到shaft_refuge_pos；"
                "若shaft_needs_extension则沿原主矿道mine_down，不另挖应急洞。")
    if len(construction)>=2 and all(not r.get("ok") and
            (r.get("progress") or {}).get("home_pos") for r in construction[-2:]):
        p=construction[-1]["progress"]
        if p.get("detail")=="home_unreachable":
            return "基地距离过远：先沿导航到home_approach_pos，禁止原地重复setup_shelter；仅允许施工器评估低投入旧址迁移。"
        if p.get("build_phase")=="blocked":
            return "原基地施工受阻：保留已确认结构，调整安全施工站位或评估换址；不要因卡死盲目远离基地。"
    last_two = recent_steps[-2:]
    def tool_failure(step):
        if not isinstance(step, dict):
            return False
        result = step.get("skill_result") if isinstance(step.get("skill_result"), dict) else step
        decision = step.get("parsed_decision") if isinstance(step.get("parsed_decision"), dict) else step
        return ((step.get("skill") or decision.get("skill")) == "mine_down"
                and result.get("ok") is not True and result.get("error") == "need_better_tool")
    if all(tool_failure(step) for step in last_two):
        latest = last_two[-1]
        result = latest.get("skill_result") if isinstance(latest.get("skill_result"), dict) else latest
        progress = result.get("progress") if isinstance(result.get("progress"), dict) else {}
        hint = progress.get("next_step_hint") or (
            'craft_chain(item="stone_pickaxe")；若地下缺木头则 '
            'explore_move(direction="up", distance=12)')
        return f"连续2次 mine_down 缺合适镐：下一步必须 {hint}，禁止继续原样重试 mine_down。"
    if len(recent_steps) >= 6:
        checkpoints = [s.get("checkpoint") for s in recent_steps[-6:]
                       if isinstance(s, dict)]
        if (len(checkpoints) == 6 and all(isinstance(c, dict) and
                _pos(c.get("pos")) and _integer(c.get("items"), 0, 10**9) and
                _integer(c.get("advancements"), 0, 10**6) for c in checkpoints)):
            points = [c["pos"] for c in checkpoints]
            spread = max(math.dist(a, b) for a in points for b in points)
            # Vertical travel through a tight shaft is genuine displacement,
            # even when horizontal range and advancement score stay flat.
            vertical_progress = abs(points[-1][1] - points[0][1]) >= 2
            if (not vertical_progress and spread < 5 and
                    max(c["items"] for c in checkpoints) <= checkpoints[0]["items"] and
                    max(c["advancements"] for c in checkpoints) <=
                    checkpoints[0]["advancements"]):
                return ("最近6步空间卡死：移动半径<5格且物品与Advancement均无新增；"
                        "分析失败原因并调整执行方法、目标或行动路径，避免原样重试。")
            h_spread = max(math.hypot(a[0] - b[0], a[2] - b[2])
                           for a in points for b in points)
            if (not vertical_progress and h_spread < 8 and
                    max(c["advancements"] for c in checkpoints) <=
                    checkpoints[0]["advancements"]):
                crater_ops = 0
                for s in recent_steps[-6:]:
                    dec = s.get("parsed_decision") if isinstance(s.get("parsed_decision"), dict) else s
                    res = s.get("skill_result") if isinstance(s.get("skill_result"), dict) else s
                    sk = s.get("skill") or dec.get("skill")
                    args = s.get("args") if isinstance(s.get("args"), dict) else (dec.get("args") or {})
                    if (sk == "mine_down" or
                            (sk == "explore_move" and args.get("direction") == "up") or
                            (sk == "interact_world" and args.get("action") == "setup_shelter" and res.get("ok") is not True)):
                        crater_ops += 1
                if crater_ops >= 4:
                    return ("最近6步在同一浅坑内反复下挖/上行/建家（水平范围<8格、纵向净位移<2格且无新成就）："
                            "可能在原地循环；结合实际高度变化和执行反馈判断是否调整路径或目标。")
    last = recent_steps[-3:]
    names = []
    for step in last:
        if not isinstance(step, dict):
            return None
        decision = step.get("parsed_decision")
        decision = decision if isinstance(decision, dict) else {}
        names.append(step.get("skill") or decision.get("skill"))
    if len(names) != 3 or not names[0] or len(set(names)) != 1:
        return None
    for step in last:
        result = step.get("skill_result") if isinstance(step.get("skill_result"), dict) else step
        if result.get("ok") is True and _has_progress(result.get("progress")):
            return None
    return (f"连续3次 {names[0]} 未取得可验证进展；"
            "结合任务目标和失败反馈调整方法，条件未变时不要原样重试。")


def parse_skill_call(raw: Any) -> tuple[dict | None, str | None]:
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError) as exc:
        return None, f"SkillCall JSON 解析失败：{type(exc).__name__}"
    problem = validate_skill_call(value)
    return (None, problem) if problem else (value, None)
