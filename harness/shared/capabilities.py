"""Normal-survival Minecraft API surface for the teacher, with bounded args.

These schemas expose player capabilities, not session administration. Their
result verification is intentionally pragmatic for fast development: an API
acknowledgement is distinguished from an observed physical effect.
"""
from __future__ import annotations

import math
import re

WORD = re.compile(r"^[a-z][a-z0-9_]{0,79}$")
OBSERVE_TOOLS = frozenset({
    "/status", "/inventory", "/find_blocks", "/get_entities", "/events",
    "/get_block", "/advancements", "/window/view", "/recipe/lookup",
})
ACTION_TOOLS = frozenset({
    "/place", "/interact", "/attack", "/shoot", "/use_item", "/posture",
    "/drop", "/control", "/look", "/window/act", "/dismount",
})
EXTRA_TOOLS = OBSERVE_TOOLS | ACTION_TOOLS
GET_TOOLS = frozenset({"/status", "/inventory", "/events"})
SESSION_ONLY = frozenset({
    "/auth/login", "/auth/logout", "/connect", "/disconnect", "/stop", "/chat",
})


def _coords(value):
    return (isinstance(value, (list, tuple)) and len(value) == 3 and
            all(type(x) in (int, float) and math.isfinite(x) for x in value))


def _item(value):
    return isinstance(value, str) and WORD.fullmatch(value) is not None


def _inv(obs, item):
    return sum(int(x.get("count") or 0) for x in obs.get("inventory", [])
               if x.get("name") == item)


def _pos(obs):
    return (obs.get("player") or {}).get("pos")


def _near(obs, target, radius=7):
    here = _pos(obs)
    return _coords(here) and _coords(target) and math.dist(here, target) <= radius


def _target_entity(obs, eid):
    return (type(eid) is int and
            any(e.get("id") == eid for e in obs.get("nearby_entities", [])))


def _target_pos(args):
    if all(k in args for k in ("x", "y", "z")):
        return [args["x"], args["y"], args["z"]]
    if "pos" in args:
        return args["pos"]
    return None


def validate_extra(obs: dict, tool: str, args: dict) -> str | None:
    if tool not in EXTRA_TOOLS:
        return "unknown_capability"
    if not isinstance(args, dict):
        return "invalid_capability_args"
    if tool in {"/status", "/inventory"}:
        return None if not args else "read_args_not_empty"
    if tool == "/events":
        return None if (set(args) <= {"since", "limit"} and
                        type(args.get("since", 0)) is int and args.get("since", 0) >= 0 and
                        type(args.get("limit", 30)) is int and
                        1 <= args.get("limit", 30) <= 100) else "invalid_events_args"
    if tool == "/recipe/lookup":
        items = args.get("items")
        return None if (set(args) <= {"items", "max_recipes"} and
                        isinstance(items, list) and 1 <= len(items) <= 16 and
                        all(_item(item) for item in items) and
                        type(args.get("max_recipes", 16)) is int and
                        1 <= args.get("max_recipes", 16) <= 32) else "invalid_recipe_lookup_args"
    if tool == "/get_block":
        return None if (set(args) == {"x", "y", "z"} and
                        _near(obs, _target_pos(args), 8)) else "unobserved_get_block_target"
    if tool == "/find_blocks":
        kinds = args.get("types")
        props = args.get("properties")
        mature = args.get("mature")
        props_ok = (props is None or (
            isinstance(props, dict) and 1 <= len(props) <= 8 and
            all(_item(k) and type(v) in (str, int, bool) for k, v in props.items())))
        return None if (set(args) <= {"types", "radius", "limit", "properties", "mature"} and
                        isinstance(kinds, list) and 1 <= len(kinds) <= 12 and
                        all(_item(k) for k in kinds) and
                        type(args.get("radius", 16)) is int and
                        1 <= args.get("radius", 16) <= 128 and
                        type(args.get("limit", 10)) is int and
                        1 <= args.get("limit", 10) <= 30 and props_ok and
                        ("mature" not in args or type(mature) is bool)) else "invalid_find_blocks_args"
    if tool == "/get_entities":
        kinds = args.get("types", ["hostile", "animal", "item"])
        return None if (set(args) <= {"radius", "types"} and
                        isinstance(kinds, list) and 1 <= len(kinds) <= 5 and
                        all(_item(k) for k in kinds) and
                        type(args.get("radius", 18)) is int and
                        1 <= args.get("radius", 18) <= 24) else "invalid_entities_args"
    if tool == "/advancements":
        namespace = args.get("namespace")
        ids = args.get("ids")
        return None if (set(args) <= {"status", "include_recipes", "namespace",
                                     "ids", "include_criteria"} and
                        args.get("status", "all") in
                        {"all", "completed", "in_progress", "not_started"} and
                        type(args.get("include_recipes", False)) is bool and
                        type(args.get("include_criteria", True)) is bool and
                        ("namespace" not in args or
                         (isinstance(namespace, str) and 1 <= len(namespace) <= 64)) and
                        ("ids" not in args or (isinstance(ids, list) and len(ids) <= 32 and
                                         all(isinstance(i, str) and 1 <= len(i) <= 128
                                             for i in ids)))) else "invalid_advancement_args"
    if tool in {"/place", "/interact", "/window/view", "/window/act"}:
        if tool == "/place":
            item = args.get("item")
            target = _target_pos(args)
            if not _item(item) or _inv(obs, item) < 1:
                return "missing_place_item"
            if set(args) == {"item"}:
                return None  # Server autoPlaceSite checks solid support/headroom.
            return None if (set(args) == {"item", "x", "y", "z"} and
                            _near(obs, target, 5)) else "unverified_place_target"
        if tool == "/interact":
            target = _target_pos(args)
            if not set(args) <= {"x", "y", "z", "entity_id", "item"}:
                return "invalid_interact_keys"
            if "item" in args and (_inv(obs, args["item"]) < 1 or not _item(args["item"])):
                return "missing_interact_item"
            if "entity_id" in args:
                return None if (_target_entity(obs, args["entity_id"]) and
                                len(set(args) - {"item", "entity_id"}) == 0) else "unobserved_interact_entity"
            return None if ({"x", "y", "z"} <= set(args) and
                            _near(obs, target, 6)) else "unobserved_interact_target"
        # Window targets must come from visible blocks or a witnessed entity.
        target = args.get("target") or {}
        if not isinstance(target, dict):
            return "invalid_window_target"
        target_pos = _target_pos(target)
        grounded = (_target_entity(obs, target.get("entity_id")) if
                    "entity_id" in target else
                    _near(obs, target_pos, 6) if target_pos else False)
        if not grounded or set(target) - {"x", "y", "z", "entity_id"}:
            return "unobserved_window_target"
        if tool == "/window/view":
            return None if set(args) == {"target"} else "invalid_window_view_args"
        ops = args.get("ops")
        valid_ops = {"put", "take", "select", "text"}
        return None if (set(args) == {"target", "ops"} and isinstance(ops, list) and
                        1 <= len(ops) <= 6 and
                        all(isinstance(op, dict) and op.get("op") in valid_ops
                            for op in ops)) else "invalid_window_ops"
    if tool in {"/attack", "/shoot"}:
        eid = args.get("entity_id")
        if not _target_entity(obs, eid):
            return "unobserved_attack_target"
        if tool == "/attack":
            chase = args.get("chase", True)
            feedback = args.get("feedback", False)
            interval = args.get("interval_ms", 625)
            target = next(e for e in obs.get("nearby_entities", [])
                          if e.get("id") == eid)
            stationary_close = (chase is not False or
                                (type(target.get("dist")) in (int, float) and
                                 0 <= target["dist"] <= 3.5))
            return None if (set(args) <= {"entity_id", "timeout", "max_hits",
                                         "interval_ms", "chase", "feedback"} and
                            type(args.get("timeout", 2000)) is int and
                            100 <= args.get("timeout", 2000) <= 3000 and
                            type(args.get("max_hits", 2)) is int and
                            1 <= args.get("max_hits", 2) <= 3 and
                            type(interval) is int and 50 <= interval <= 5000 and
                            type(chase) is bool and type(feedback) is bool and
                            stationary_close) else "unsafe_attack_budget"
        return None if (set(args) <= {"entity_id", "weapon", "charge_ms"} and
                        args.get("weapon", "bow") in {"bow", "crossbow", "trident"} and
                        type(args.get("charge_ms", 1000)) is int and
                        200 <= args.get("charge_ms", 1000) <= 2000) else "invalid_shoot_args"
    if tool == "/use_item":
        item = args.get("item")
        return None if (set(args) <= {"item", "ms", "timeout", "source"} and
                        _item(item) and _inv(obs, item) > 0 and
                        type(args.get("ms", 1000)) is int and 50 <= args.get("ms", 1000) <= 3000 and
                        type(args.get("timeout", 3000)) is int and
                        100 <= args.get("timeout", 3000) <= 10000 and
                        args.get("source", "hand") in {"hand", "off-hand"}) else "invalid_use_item_args"
    if tool == "/posture":
        return None if (set(args) <= {"sneak", "shield", "jump"} and args and
                        all(type(v) is bool for v in args.values())) else "invalid_posture_args"
    if tool == "/drop":
        item = args.get("item")
        return None if (set(args) == {"item", "count"} and _item(item) and
                        type(args.get("count")) is int and
                        1 <= args["count"] <= _inv(obs, item)) else "invalid_drop_args"
    if tool == "/control":
        allowed = {"forward", "back", "left", "right", "jump", "sneak",
                   "sprint", "yaw", "pitch", "ms", "wait"}
        motion = ("forward", "back", "left", "right", "jump", "sneak")
        return None if (set(args) <= allowed and args.get("wait") is True and
                        type(args.get("ms")) is int and 50 <= args["ms"] <= 700 and
                        any(args.get(k) is True for k in motion) and
                        all(type(args[k]) is bool for k in allowed & set(args)
                            if k in {"forward", "back", "left", "right", "jump", "sneak", "sprint", "wait"}) and
                        all(type(args[k]) in (int, float) and math.isfinite(args[k])
                            for k in ("yaw", "pitch") if k in args)) else "invalid_control_bounds"
    if tool == "/look":
        if set(args) == {"entity_id"} and _target_entity(obs, args["entity_id"]):
            return None
        if set(args) == {"yaw", "pitch"} and all(
                type(args[k]) in (int, float) and math.isfinite(args[k])
                for k in ("yaw", "pitch")):
            return None
        if set(args) == {"x", "y", "z"} and _near(obs, _target_pos(args), 8):
            return None
        return "invalid_look_args"
    if tool == "/dismount":
        return None if not args and (obs.get("player") or {}).get("in_vehicle") else "not_riding"
    return "unknown_capability"


def verify_extra(before: dict, after: dict, tool: str,
                 args: dict, result: dict) -> tuple[bool, str]:
    """Return a *typed* success reason, never claim a building is safe."""
    if tool in OBSERVE_TOOLS:
        return True, "observation_returned"
    if tool == "/place":
        block = after.get("action_block") or {}
        pos = result.get("pos")
        if (result.get("placed") == args.get("item") and
                _coords(pos) and block.get("name") == args["item"] and
                block.get("pos") == pos):
            return True, "placed_block_reobserved"
        return False, "place_unverified"
    if tool == "/attack":
        hits = result.get("hits", 0)
        return (type(hits) is int and hits > 0 or result.get("killed") is True,
                "server_reported_hits_or_kill")
    if tool == "/shoot":
        return (bool(result), "server_reported_shot")
    if tool == "/drop":
        return (_inv(after, args["item"]) < _inv(before, args["item"]),
                "inventory_decreased")
    if tool == "/use_item":
        return (bool(result) and
                (_inv(after, args["item"]) < _inv(before, args["item"]) or
                 (after.get("player") or {}).get("food", 0) >
                 (before.get("player") or {}).get("food", 0)),
                "item_consumption_or_food_checked")
    if tool == "/look":
        return (bool(result), "server_ack_orientation")
    if tool == "/posture":
        return (bool(result), "server_ack_posture")
    if tool == "/control":
        return (bool(result) and "ms" in result, "server_reported_bounded_control")
    if tool == "/window/act":
        return (len(result.get("done") or []) == len(args.get("ops") or []),
                "window_operations_confirmed")
    if tool == "/window/view":
        return (bool(result), "window_state_returned")
    if tool == "/dismount":
        return (result.get("dismounted") is True, "dismount_confirmed")
    if tool == "/interact":
        return (bool(result), "server_ack_interaction_effect_unchecked")
    return False, "unverified_capability"
