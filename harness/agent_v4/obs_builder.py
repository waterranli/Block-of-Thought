"""Condense real player-visible API observations into the V4 CompactState."""
from __future__ import annotations

import json
import math

from .advancement_guide import parse_completed, recommend_next, score_completed
from .schema import detect_stuck_warning
from .reachability import cache_for
from .survival_guide import guide, base_status
from .resource_runtime import _ORES
from .resource_eval import (collection_summary, gather_radius, DEFAULT_RADIUS,
                            gather_feedback_summary)
from .reflex import FOODS, item_counts, _trusted_oxygen
from .shaft_route import shaft_for, night_refuge_target
from .terrain import terrain_state, mobility_state, surface_reached, is_on_surface
from .home_memory import current_home
from .shelter import emergency_space
from .world_memory import compact_summary, record_observation, nearby_ore_sightings

MAX_COMPACT_CHARS = 4400  # Conservative JSON-character proxy for <1500 tokens.
MAX_BLOCK_TYPES = 20
MAX_ITEMS = 48
HOSTILES = frozenset(("hostile", "monster"))
ANIMALS = frozenset(("sheep", "cow", "pig", "chicken", "rabbit", "mooshroom"))
RAW_FOODS = frozenset(("beef", "porkchop", "mutton", "chicken", "rabbit",
                       "raw_beef", "raw_porkchop", "raw_mutton", "raw_chicken",
                       "raw_rabbit", "raw_cod", "raw_salmon"))


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _as_list(value):
    return value if isinstance(value, list) else []


def _coord(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in value):
        return None
    return [round(float(x), 2) for x in value]


def _distance(pos, center):
    if pos is None or center is None:
        return float("inf")
    return math.dist(pos, center)


_BULK_TERRAIN_ITEMS = frozenset((
    "cobblestone", "cobbled_deepslate", "stone", "deepslate", "dirt",
    "coarse_dirt", "gravel", "sand", "red_sand", "granite", "diorite",
    "andesite", "tuff", "netherrack", "calcite", "basalt", "blackstone",
))
_HIGH_VALUE_ITEMS = frozenset((
    "raw_iron", "iron_ingot", "iron_nugget", "diamond", "raw_gold", "gold_ingot",
    "emerald", "coal", "charcoal", "stick", "crafting_table", "furnace",
    "blast_furnace", "torch", "shield", "bucket", "water_bucket", "lava_bucket",
    "flint_and_steel", "flint", "bow", "arrow", "obsidian", "ender_pearl",
    "blaze_rod", "chest", "shears", "string", "leather", "wheat", "bread",
    "cooked_beef", "cooked_porkchop", "cooked_mutton", "cooked_chicken",
    "cooked_rabbit", "cooked_cod", "cooked_salmon", "baked_potato", "apple",
    "golden_apple", "carrot", "melon_slice", "sweet_berries", "pumpkin_pie",
)) | RAW_FOODS


def _inv_sort_key(kv):
    name, count = kv
    if (name in _HIGH_VALUE_ITEMS or
            name.endswith(("_pickaxe", "_sword", "_axe", "_shovel", "_hoe",
                           "_helmet", "_chestplate", "_leggings", "_boots",
                           "_log", "_planks", "_bed", "_wool", "_ore"))):
        tier = 0
    elif name in _BULK_TERRAIN_ITEMS:
        tier = 2
    else:
        tier = 1
    return (tier, -count, name)


def _inventory(raw):
    inv = raw.get("inventory", {})
    if isinstance(inv, dict) and "items" not in inv:
        counts = {str(k): int(v) for k, v in inv.items()
                  if isinstance(k, str) and type(v) is int and v > 0}
        return dict(sorted(counts.items(), key=_inv_sort_key)[:MAX_ITEMS])
    items = inv.get("items", []) if isinstance(inv, dict) else inv
    counts = {}
    for item in _as_list(items):
        if not isinstance(item, dict):
            continue
        name, count = item.get("name"), item.get("count")
        if isinstance(name, str) and type(count) is int and count > 0:
            counts[name] = counts.get(name, 0) + count
    return dict(sorted(counts.items(), key=_inv_sort_key)[:MAX_ITEMS])


def _scan_blocks(raw, scan_memory, center):
    found = []
    for block in _as_list(raw.get("visible_blocks")):
        if isinstance(block, dict):
            found.append((block.get("name"), block.get("pos"), 0))
    nearby = _as_dict(raw.get("nearby"))
    for source, stale in ((nearby.get("blocks"), 0), (scan_memory, 1)):
        if not isinstance(source, dict):
            continue
        source = _as_dict(source.get("found", source.get("blocks", source)))
        for name, positions in source.items():
            if not isinstance(name, str):
                continue
            for pos in _as_list(positions)[:24]:
                found.append((name, pos, stale))
    entries = {}
    for name, pos, stale in found:
        pos = _coord(pos)
        if not isinstance(name, str) or not name or pos is None:
            continue
        entries.setdefault(name, []).append((stale, _distance(pos, center), pos))
    for name in entries:
        mineral = ("stone" in name or "deepslate" in name or name.endswith("_ore"))
        entries[name] = [row[2] for row in sorted(entries[name], key=lambda row: (
            0 if not mineral or center is None or
                 row[2][1] >= center[1] - 2 else 1,
            row[0], row[1]))]
        unique = []
        for pos in entries[name]:
            if pos not in unique:
                unique.append(pos)
            if len(unique) == 3:
                break
        entries[name] = unique
    # Preserve nearby useful objects even if common stone types dominate scans.
    def rank(name):
        important = ("log", "iron_ore", "diamond_ore", "coal_ore",
                     "crafting_table", "furnace", "chest", "bed", "obsidian",
                     "sweet_berry_bush", "hay_block", "wheat", "melon", "pumpkin")
        return (0 if any(x in name for x in important) else 1,
                min(_distance(x, center) for x in entries[name]), name)
    return {name: entries[name] for name in sorted(entries, key=rank)[:MAX_BLOCK_TYPES]}


def _entities(raw, center, blocked_ids=frozenset(), cache=None):
    source = raw.get("nearby_entities")
    if source is None:
        source = _as_dict(raw.get("nearby")).get("entities", [])
    entities, drops = [], []
    for entity in _as_list(source):
        if not isinstance(entity, dict):
            continue
        if type(entity.get("id")) is int and entity["id"] in blocked_ids:
            continue
        if (cache is not None and type(entity.get("id")) is int and
                cache.entity_blocked(entity["id"])):
            continue
        pos = _coord(entity.get("pos"))
        if (center and pos and center[1] < 55 and
                abs(pos[1] - center[1]) > 5 and
                math.hypot(pos[0] - center[0], pos[2] - center[2]) > 6):
            continue
        dist = entity.get("dist")
        if not isinstance(dist, (float, int)) or isinstance(dist, bool):
            dist = _distance(pos, center)
        if not math.isfinite(dist):
            dist = 9999.0
        name = entity.get("name")
        entry = {"id": entity.get("id"), "name": name,
                 "type": entity.get("type"), "dist": round(float(dist), 1)}
        if entity.get("type") == "item" or name == "item":
            entry = {"id": entity.get("id"), "item": str(entity.get("item") or ""),
                     "dist": round(float(dist), 1)}
            if pos:
                entry["pos"] = [round(float(v), 2) for v in pos]
            drops.append(entry)
        else:
            entities.append(entry)
    entities.sort(key=lambda e: (0 if e["type"] in HOSTILES else
                                 1 if e["name"] in ANIMALS else 2,
                                 0 if e["name"] in ("sheep", "cow") else 1, e["dist"]))
    animal_seen = 0
    limited = []
    for entry in entities:
        if entry["name"] in ANIMALS:
            if entry["dist"] > 24 or animal_seen >= 4:
                continue
            animal_seen += 1
        limited.append(entry)
    drops.sort(key=lambda e: e["dist"])
    return limited[:8], drops[:5]


def _recent_steps(steps, *, limit=4, full_progress=False):
    result = []
    for step in _as_list(steps)[-limit:]:
        if not isinstance(step, dict):
            continue
        decision = _as_dict(step.get("parsed_decision"))
        observed = _as_dict(step.get("skill_result"))
        args = step.get("args", decision.get("args", {}))
        progress = step.get("progress", observed.get("progress"))
        if isinstance(progress, dict) and full_progress:
            # Only actionable diagnostics belong in the teacher context;
            # keep descriptive keys and avoid giant nested API responses.
            useful = (
                "status", "partial", "detail", "block", "navigation_status",
                "goal_met", "requested_count", "remaining_count",
                "protection_reason", "next_step_hint", "pickup_failures",
                "to", "target_pos", "target_block", "approach",
                "remaining_distance", "distance_reduced", "moved",
                "climbed", "remaining_steps", "surface_reached",
                "blocker_pos", "blocker_block", "breach_pos",
                "stair_error", "fallback_skipped_reason",
                "return_anchor", "support_restored", "pickup_verified",
                "gained", "steps_completed", "discovered_ores", "error")
            full = progress
            progress = {key: full[key] for key in useful if key in full}
            if step.get("skill", decision.get("skill")) == "gather_block":
                source = step.get("progress", observed.get("progress")) or full
                progress.update(gather_feedback_summary(source))
            if isinstance(progress.get("next_step_hint"), str):
                progress["next_step_hint"] = progress["next_step_hint"][:160]
        elif isinstance(progress, dict):
            if step.get("skill",decision.get("skill"))=="explore_move":
                progress={k:progress[k] for k in ("navigation_status","reached","target","distance_after",
                    "distance_reduced","moved","climbed","surface_reached","detail","movement_error","night_activity","night_cells","night_volume","night_rejections") if k in progress}
            else:
                progress = dict(list(progress.items())[:3])
            if step.get("skill", decision.get("skill")) == "scan_surroundings":
                found = progress.get("found")
                if isinstance(found, dict):
                    progress["found"] = {
                        k: {"count": len(v), "nearest": v[:2]}
                        for k, v in found.items() if isinstance(v, list)
                    }
            if step.get("skill",decision.get("skill"))=="mine_down":
                full=_as_dict(step.get("progress",observed.get("progress")))
                for k in ("steps_completed","obstruction","local_stone_ready","shallow_budget"):
                    if k in full:progress[k]=full[k]
            if step.get("skill", decision.get("skill")) == "gather_block":
                progress.pop("blocked_positions", None)
                full=_as_dict(step.get("progress",observed.get("progress")))
                for k in ("collection","access","preparation_dug","preparation_placed","pickup_rejections","cleared_obstructions","night_rejections","target_gain","night_prepared","detail"):
                    if k in full:progress[k]=full[k]
        row = {
            "skill": step.get("skill", decision.get("skill")),
            "args": dict(list(_as_dict(args).items())[:5]),
            "ok": step.get("ok", observed.get("ok")),
            "error": step.get("error", observed.get("error")),
        }
        if progress:
            row["progress"] = progress
        if step.get("fallback", decision.get("fallback")):
            row["fallback"] = True
            row["fallback_reason"] = str(step.get("fallback_reason", decision.get("fallback_reason")) or "unknown")[:180]
        result.append(row)
    return result


def _reflex_events(alerts):
    rows = []
    for event in _as_list(alerts)[-4:]:
        if not isinstance(event, dict):
            continue
        row = {}
        for name in ("kind", "type", "event", "action", "ok", "error", "detail"):
            if name in event:
                value = event[name]
                row[name] = value[:120] if isinstance(value, str) else value
        rows.append(row)
    return rows


def _snapshot(mc, raw, step_idx, inv, events):
    explicit = raw.get("advancements")
    if isinstance(explicit, (dict, list)):
        response = explicit if isinstance(explicit, dict) else {"advancements": explicit}
        return parse_completed(response)
    cache = _as_dict(getattr(mc, "_agent_v4_adv_cache", {}))
    signature = tuple(sorted(inv.items()))
    event_change = any(_as_dict(e).get("type") in ("advancement", "pickup", "death")
                       for e in _as_list(events))
    should_refresh = (not cache or step_idx % 3 == 0 or
                      signature != cache.get("inventory") or event_change)
    if should_refresh:
        try:
            response = mc.call("/advancements", {"status": "completed", "include_recipes": False})
            completed = parse_completed(response)
            setattr(mc, "_agent_v4_adv_cache", {
                "inventory": signature, "completed": completed, "step": step_idx
            })
            return completed
        except Exception:
            # Read-only API failure is not fatal; stale completion data is clearly
            # preferable to fabricating missing advancement information.
            pass
    return set(cache.get("completed") or ())


def _compact_size(state):
    return len(json.dumps(state, ensure_ascii=False, separators=(",", ":"), default=str))


def _time_summary(time_of_day):
    if type(time_of_day) not in (int, float) or not math.isfinite(time_of_day):
        return "unknown"
    tick = int(time_of_day) % 24000
    if tick >= 23000:
        mins = round(((24000 - tick) + 10500) / 1200.0, 1)
        return f"清晨刚天亮(安全白天, 距黄昏约{mins}分钟)"
    if tick < 10500:
        mins = round((10500 - tick) / 1200.0, 1)
        return f"白天(安全, 距黄昏约{mins}分钟)"
    if tick < 12500:
        secs = int((12500 - tick) / 20)
        return f"黄昏(约{secs}秒后入夜, 准备避险或回家)"
    mins = round((23000 - tick) / 1200.0, 1)
    return f"夜晚(距天亮约{mins}分钟)"


def day_phase(time_of_day):
    """Vanilla day ticks; 23000-23999 is dawn, not dangerous night."""
    if type(time_of_day) not in (int, float) or not math.isfinite(time_of_day):
        return "unknown"
    tick = time_of_day % 24000
    if 10500 <= tick < 12500:
        return "dusk"
    if 12500 <= tick < 23000:
        return "night"
    return "day"


def _fit_budget(state, max_chars=MAX_COMPACT_CHARS):
    """Truncate only optional detail, never core safety or score fields."""
    nearby = state["nearby"]
    while _compact_size(state) > max_chars:
        if len(nearby.get("collection_hints", {})) > 3:
            nearby["collection_hints"].pop(next(reversed(nearby["collection_hints"])))
        elif len(nearby["blocks"]) > 3:
            key = next(reversed(nearby["blocks"]))
            nearby["blocks"].pop(key)
            nearby.get("collection_hints", {}).pop(key, None)
        elif any(len(x) > 1 for x in nearby["blocks"].values()):
            key = next(k for k, v in nearby["blocks"].items() if len(v) > 1)
            nearby["blocks"][key].pop()
            nearby.get("collection_hints", {}).pop(key, None)
        elif nearby.get("collection_hints"):
            nearby["collection_hints"].pop(next(reversed(nearby["collection_hints"])))
        elif len(nearby["entities"]) > 2:
            nearby["entities"].pop()
        elif len(nearby["drops"]) > 1:
            nearby["drops"].pop()
        elif len((state.get("world_memory") or {}).get("landmarks", [])) > 2:
            state["world_memory"]["landmarks"].pop()
        elif len((state.get("world_memory") or {}).get("avoid_zones", [])) > 1:
            state["world_memory"]["avoid_zones"].pop()
        elif len(state["recent_steps"]) > 2:
            state["recent_steps"].pop(0)
        elif len(state["advancements"]["recommended_next"]) > 2:
            state["advancements"]["recommended_next"].pop()
        elif isinstance(state.get("spatial"), dict) and any(
                k in state["spatial"] for k in ("local_edit_hints", "map_5x5", "entities_rel", "resources_rel")):
            for k in ("local_edit_hints", "map_5x5", "entities_rel", "resources_rel"):
                if k in state["spatial"]:
                    state["spatial"].pop(k)
                    break
        elif len(state["inventory"]) > 20:
            state["inventory"].pop(next(reversed(state["inventory"])))
        elif len(state["reflex_alerts"]) > 1:
            state["reflex_alerts"].pop(0)
        elif any("progress" in x for x in state["recent_steps"][:-2]):
            next(x for x in state["recent_steps"][:-2]
                 if "progress" in x).pop("progress")
        elif len(state["recent_steps"]) > 2:
            state["recent_steps"].pop(0)
        elif isinstance(state.get("world_memory"), dict) and state["world_memory"]:
            state["world_memory"].pop(next(reversed(state["world_memory"])))
        elif len(state["inventory"]) > 14:
            state["inventory"].pop(next(reversed(state["inventory"])))
        elif state["reflex_alerts"]:
            state["reflex_alerts"].pop(0)
        elif len(nearby.get("ore_rel", {})) > 3:
            nearby["ore_rel"].pop(next(reversed(nearby["ore_rel"])))
        elif nearby["blocks"]:
            nearby["blocks"].pop(next(reversed(nearby["blocks"])))
        elif state["recent_steps"]:
            state["recent_steps"].pop(0)
        elif len(state["inventory"]) > 8:
            state["inventory"].pop(next(reversed(state["inventory"])))
        else:
            break
    return state


def build_compact_state(mc, raw_obs, recent_steps, scan_memory, reflex_alerts,
                        stuck_warning, step_idx, *, v5_mode=False) -> dict:
    """Build stable, small policy input from the live, non-privileged API data."""
    raw = _as_dict(raw_obs)
    player = _as_dict(raw.get("player") or raw.get("status"))
    inv = _inventory(raw)
    full_inv = item_counts(raw)
    center = _coord(player.get("pos"))
    cache = cache_for(mc, center)
    blocks = _scan_blocks(raw, scan_memory, center)
    home_state = current_home(mc, player.get("dimension"))
    if hasattr(mc, "base") and center is not None:
        from .voxel_cache import LocalVoxelCache
        LocalVoxelCache(mc).prefetch_sections(center, radius_blocks=5)
    terrain = terrain_state(mc, raw, probe=hasattr(mc,"base"), step=int(step_idx), recent_steps=recent_steps)
    burrow = emergency_space(mc, {**player, "terrain": terrain})
    if burrow and burrow.get("sealed"):
        terrain.update(state="underground", confidence="high", source="verified_shelter")
    mobility = mobility_state(recent_steps)
    underground = True if terrain["state"] == "underground" else (False if terrain["state"] == "surface" else None)
    player.update(terrain=terrain, mobility=mobility, underground=underground,
                  water_recovery=cache.water_active or bool(player.get("in_water") or player.get("submerged")))
    raw["player"] = player
    ore_current = {}
    # Underground policy input gets one bounded ore observation per step.
    if center and underground:
        try:
            reply = mc.call("/find_blocks", {
                "types": list(_ORES), "radius": 20, "limit": 18})
            ores = (reply.get("result") or {}).get("blocks") or []
        except Exception:
            ores = []
        seen = {}
        for ore in ores:
            if not isinstance(ore, dict):
                continue
            name, pos = ore.get("name"), _coord(ore.get("pos"))
            if isinstance(name, str) and pos and not cache.block_blocked(name, pos):
                ore_current.setdefault(name, set()).add(tuple(pos))
                seen.setdefault(name, [])
                if pos not in seen[name] and len(seen[name]) < 3:
                    seen[name].append(pos)
        blocks = {**{key: (points + blocks.get(key, []))[:3]
                     for key, points in seen.items()},
                  **{key: points for key, points in blocks.items() if key not in seen}}
    blocks = {name: visible for name, positions in list(blocks.items())[:MAX_BLOCK_TYPES]
              if (visible := [p for p in positions if not cache.block_blocked(name, p)])}
    current = {}
    for block in _as_list(raw.get("visible_blocks")):
        if isinstance(block, dict) and isinstance(block.get("name"), str):
            pos = _coord(block.get("pos"))
            if pos is not None:
                current.setdefault(block["name"], set()).add(tuple(pos))
    for name, positions in _as_dict(_as_dict(raw.get("nearby")).get("blocks")).items():
        for value in _as_list(positions):
            pos = _coord(value)
            if pos is not None:
                current.setdefault(name, set()).add(tuple(pos))
    for name, positions in ore_current.items():
        current.setdefault(name, set()).update(positions)
    collection_hints = {name: collection_summary(
        name, positions, current.get(name, set()), center,
        gather_radius(DEFAULT_RADIUS, bool(center and underground and "ore" in name)))
        for name, positions in blocks.items()}
    blocked_ids = cache.active_entities()
    # The generic observation reserves only an 18-block entity radius.
    # Add a small, read-only 24-block passive-mob query for food/wool planning.
    animals = []
    if hasattr(mc, "base"):  # Actual Minecraft client; preserve offline mock call cadence.
        try:
            animals = (mc.call("/get_entities", {"radius": 24,
                        "types": ["sheep", "cow", "pig", "chicken"]}).get("result") or {}).get("entities") or []
        except Exception:
            pass
    source = _as_list(raw.get("nearby_entities") or _as_dict(raw.get("nearby")).get("entities"))
    known = {e.get("id") for e in source if isinstance(e, dict)}
    merged = source + [e for e in animals if isinstance(e, dict) and e.get("id") not in known]
    if animals:
        raw["nearby_entities"] = merged
    entities, drops = _entities({"nearby_entities": merged}, center, blocked_ids, cache=cache)
    threat = _as_dict(raw.get("_agent_v4_threats"))
    exposure = {entry.get("id"): bool(entry.get("exposed"))
                for key in ("immediate_hostiles", "watched_hostiles")
                for entry in _as_list(threat.get(key)) if isinstance(entry, dict)}
    for entity in entities:
        if entity.get("id") in exposure:
            entity["exposed"] = exposure[entity["id"]]
    completed = _snapshot(mc, raw, int(step_idx), inv, raw.get("recent_events"))
    equipment = _as_dict(raw.get("equipment"))
    armor_source = equipment.get("armor", raw.get("armor", {}))
    if isinstance(armor_source, dict):
        armor = [x.get("name") for x in armor_source.values() if isinstance(x, dict) and x.get("name")]
    else:
        armor = [x.get("name") if isinstance(x, dict) else x for x in _as_list(armor_source)]
    held = player.get("held", equipment.get("held"))
    if isinstance(held, dict):
        held = held.get("name")
    steps = _recent_steps(recent_steps, limit=8 if v5_mode else 4, full_progress=v5_mode)
    warning = stuck_warning or detect_stuck_warning(steps)
    if isinstance(warning, str):
        warning = warning[:240]
    food_count = sum(n for name, n in full_inv.items()
                     if name in RAW_FOODS or name in FOODS)
    home_pos = (_coord(home_state.get("home_pos")) if home_state else
                None if getattr(mc, "_agent_v4_emergency_shelter", None) else
                _coord(getattr(mc, "_agent_v4_home_pos", None)))
    log_count = sum(n for name, n in full_inv.items()
                    if name.endswith(("_log", "_stem")))
    plank_count = sum(n for name, n in full_inv.items()
                      if name.endswith("_planks"))
    stone_plus = any(full_inv.get(name, 0) > 0 for name in (
        "stone_pickaxe", "iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe"))
    stone_axe = any(full_inv.get(name, 0) > 0 for name in (
        "stone_axe", "iron_axe", "diamond_axe", "netherite_axe"))
    missing = []
    if not stone_plus:
        missing.append("stone_pickaxe")
    if not stone_axe:
        missing.append("stone_axe")
    if log_count < 6 and plank_count < 16:
        missing.append("wood")
    if food_count < 4:
        missing.append("food")
    preparation = {"ready": not missing, "missing": missing}
    shaft = shaft_for(mc)
    night_refuge = (night_refuge_target(mc, center,
                                      dimension=player.get("dimension"),
                                      max_distance=28) if v5_mode else None)
    if home_state and shaft and shaft.get("entry_pos") and home_pos:
        entry = shaft["entry_pos"]
        distance = math.hypot(entry[0] - home_pos[0], entry[2] - home_pos[2])
        if 5 <= distance <= 12 and home_state.get("shaft_entry_pos") != entry:
            from .home_memory import remember_home
            home_state["shaft_entry_pos"] = list(entry)
            remember_home(mc, home_state)
    base_missing = base_status(home_state)
    surface_needs = []
    if underground:
        if log_count < 6 and plank_count < 16:
            surface_needs.append("wood")
        if food_count < 4:
            surface_needs.append("food")
        if base_missing and not v5_mode:
            surface_needs.append("shelter")
        if full_inv.get("iron_ingot", 0) >= 4 or full_inv.get("raw_iron", 0) >= 6:
            surface_needs.append("iron_ready")
        if player.get("in_water") is True:
            surface_needs.append("cave_water")
    phase = day_phase(player.get("time_of_day"))
    state = {
        "step": int(step_idx),
        "player": {
            "pos": center, "dimension": str(player.get("dimension") or "unknown"),
            "health": player.get("health"), "food": player.get("food"),
            "food_count": food_count,
            "home_pos": home_pos,
            "home_dist": round(math.hypot(center[0]-home_pos[0], center[2]-home_pos[2]), 2) if center and home_pos else None,
            "home_complete": bool(home_state and home_state.get("home_complete") and not home_state.get("_needs_world_validation")),
            "home_door_installed": bool(home_state and home_state.get("home_door_installed")),
            "home_secure_now": bool(home_state and home_state.get("home_complete") and
                                    not home_state.get("_needs_world_validation") and
                                    home_state.get("home_secure_now") and center and home_pos and
                                    math.hypot(center[0]-home_pos[0], center[2]-home_pos[2]) <= 1.5 and
                                    abs(center[1]-home_pos[1]) <= 1.5),
            "home_build_phase": home_state.get("build_phase") if home_state else None,
            "home_confirmed_blocks": len(home_state.get("placed",{})) if home_state else 0,
            "home_blocked_attempts": home_state.get("blocked_attempts",0) if home_state else 0,
            "home_door_pos": home_state.get("home_door_pos") if home_state else None,
            "home_approach_pos": home_state.get("home_approach_pos") if home_state else None,
            "home_stations": sorted((home_state.get("home_stations") or {}).keys()) if home_state else [],
            "home_missing_stations": home_state.get("home_missing_stations", []) if home_state else [],
            "respawn_binding_status": home_state.get("respawn_binding_status", "unknown") if home_state else "unknown",
            "temporary_shelter": bool(getattr(mc, "_agent_v4_emergency_shelter", None)),
            "underground": underground, "terrain": terrain, "mobility": mobility,
            "surface_reached": surface_reached(terrain),
            "surface_needs": surface_needs,
            "mine_preparation": preparation,
            "shaft_entry_pos": shaft.get("entry_pos") if shaft else (home_state.get("shaft_entry_pos") if home_state else None),
            "shaft_dir": shaft.get("direction") if shaft else None,
            "shaft_night_target": night_refuge["pos"] if night_refuge else None,
            "shaft_night_distance": night_refuge["distance"] if night_refuge else None,
            "shaft_night_needs_extension": night_refuge["needs_extension"] if night_refuge else None,
            "oxygen": _trusted_oxygen(player),
            "oxygen_valid": _trusted_oxygen(player) is not None,
            "time_of_day": player.get("time_of_day"),
            "day_phase": phase,
            "shelter_sealed": bool(burrow and burrow.get("sealed")),
            "is_day": (phase == "day" if phase != "unknown" else None),
            "biome": player.get("biome"),
            "held": held, "armor": armor[:4],
            "on_fire": bool(player.get("on_fire")),
            "in_lava": bool(player.get("in_lava")),
            "in_water": bool(player.get("in_water")),
            "water_recovery": bool(player.get("water_recovery")),
            "submerged": bool(player.get("submerged")),
        },
        "inventory": inv,
        "nearby": {"blocks": blocks, "entities": entities, "drops": drops,
                   "collection_hints": collection_hints},
        "advancements": {
            "completed_count": len(completed),
            "score_est": score_completed(completed),
            "recommended_next": [],
        },
        "recent_steps": steps,
        "reflex_alerts": _reflex_events(reflex_alerts),
        "stuck_warning": warning,
    }
    dim = state["player"]["dimension"]
    if v5_mode:
        max_uses = {"wooden":59,"golden":32,"stone":131,"iron":250,"diamond":1561,"netherite":2031}
        durability = {}
        for item in _as_list(raw["inventory"].get("items") if isinstance(raw.get("inventory"),dict) else raw.get("inventory")):
            if not isinstance(item, dict):
                continue
            name = item.get("name", "")
            if not isinstance(name, str) or not name.endswith("_pickaxe"):
                continue
            maximum = max_uses.get(name.removesuffix("_pickaxe"))
            used = item.get("durability_used", 0)
            if maximum and type(used) is int and 0 <= used <= maximum:
                durability[name] = max(durability.get(name, 0), maximum-used)
        if durability:
            state["pickaxe_uses_left"] = durability
    if v5_mode:
        ore_hints = nearby_ore_sightings(mc, dim, center, raw.get("visible_blocks"))
        if ore_hints:
            state["nearby"]["discovered_ores"] = ore_hints
    if v5_mode and center is not None:
        from .spatial_view import _compass
        from .world_ops import best_tool
        # Keep this small, actionable geometry even when the larger spatial map
        # is dropped by the context budget. Relative position is not a path.
        ore_rel = {}
        for name in _ORES:
            pts = blocks.get(name, []) or state["nearby"].get("discovered_ores", {}).get(name, [])
            if not pts:
                continue
            pos = min(pts, key=lambda p: math.dist(center, p))
            dx, dy, dz = [round(b-a, 1) for a,b in zip(center,pos)]
            ore_rel[name] = {"pos":pos, "dir":_compass(dx,dz), "dy":dy,
                             "dist":round(math.dist(center,pos),1),
                             "tool_ok":bool(best_tool(full_inv,name)), "historical":not bool(blocks.get(name))}
        if ore_rel:
            state["nearby"]["ore_rel"] = dict(sorted(ore_rel.items(), key=lambda kv: (kv[1]["dist"], kv[0]))[:8])
    if cache.dimension is not None and dim != "unknown" and cache.dimension != dim:
        cache.reset()
        cache.position(center)
    if dim != "unknown":
        cache.dimension = dim
    navigation=cache.navigation_goal(dim)
    if navigation:
        state["player"]["navigation"]={k:navigation[k] for k in ("target","status","attempts","failed_attempts","no_progress_attempts")}
    previous = getattr(mc, "_agent_v4_stage", None)
    fresh_blocks = _as_dict(_as_dict(raw.get("nearby")).get("blocks"))
    table_nearby = any(_as_dict(b).get("name") == "crafting_table"
                       for b in _as_list(raw.get("visible_blocks"))) or bool(fresh_blocks.get("crafting_table"))
    stage = guide(state["player"], full_inv,
                  [] if v5_mode else base_missing, table_nearby,
                  previous, cache.active_task, recent_steps or [], home=home_state)
    if stage["current_stage"] not in ("return_surface","escape_terrain"):
        cache.active_task = stage.get("active_task")
    setattr(mc, "_agent_v4_stage", stage["current_stage"])
    state["progression_guide"] = stage
    state["advancements"]["recommended_next"] = recommend_next(
        completed, inv, player.get("dimension", "overworld"), stage=stage["current_stage"])
    from .trail_memory import trail_for
    trail = trail_for(mc)
    if center:
        prog_sig = (
            len(completed),
            full_inv.get("raw_iron", 0), full_inv.get("iron_ingot", 0),
            full_inv.get("diamond", 0), full_inv.get("coal", 0),
            sum(v for k, v in full_inv.items() if k.endswith(("_pickaxe", "_sword", "_helmet", "_chestplate", "_leggings", "_boots", "_bed", "shield", "bucket"))),
            sum(v for k, v in full_inv.items() if k.endswith(("_log", "_planks"))),
        )
        trail.record_trail(
            center,
            on_ground=player.get("on_ground") is not False,
            in_water=bool(player.get("in_water") or player.get("submerged")),
            progress_sig=prog_sig,
            is_underground=(underground is True),
        )
    if v5_mode:
        from .spatial_view import build_spatial_view
        loop_info = trail.detect_loop()
        if loop_info is not None:
            state["loop_detected"] = loop_info
        p = state["player"]
        for dead_key in (
            "home_pos", "home_dist", "home_complete", "home_door_installed",
            "home_secure_now", "home_build_phase", "home_confirmed_blocks",
            "home_blocked_attempts", "home_door_pos", "home_approach_pos",
            "home_stations", "home_missing_stations", "respawn_binding_status",
            "temporary_shelter", "mine_preparation", "surface_needs",
            "shaft_night_target", "shaft_night_distance", "shaft_night_needs_extension",
        ):
            p.pop(dead_key, None)
        p["time_summary"] = _time_summary(player.get("time_of_day"))
        # Keep only last 3 compact recent steps in v5_mode to stay within 3500-char budget
        slim_steps = []
        for row in state.get("recent_steps")[-3:]:
            sr = {"skill": row.get("skill"), "ok": row.get("ok")}
            if row.get("args"):
                sr["args"] = dict(list(row["args"].items())[:3])
            if row.get("error"):
                sr["error"] = row["error"]
            prog = row.get("progress")
            if isinstance(prog, dict):
                keep_p = {k: prog[k] for k in (
                    "status", "detail", "block", "gained", "moved", "climbed",
                    "steps_completed", "remaining_count", "still_in_water",
                    "navigation_status", "reached", "discovered_ores") if k in prog}
                if keep_p:
                    sr["progress"] = keep_p
            slim_steps.append(sr)
        state["recent_steps"] = slim_steps
        # Trim advancements to top 3 concise entries
        adv = state.get("advancements") or {}
        if isinstance(adv.get("recommended_next"), list):
            adv["recommended_next"] = [
                {"id": r.get("id"), "points": r.get("points")} if isinstance(r, dict) else r
                for r in adv["recommended_next"][:3]
            ]
        # Compact progression_guide: keep stage/goal/milestones + ultra-short next action hint for small models
        pg = state.get("progression_guide")
        if isinstance(pg, dict):
            ms = pg.get("milestones") or {}
            st_name = pg.get("current_stage")
            logs_n = sum(v for k, v in full_inv.items() if k.endswith(("_log", "_stem")))
            planks_n = sum(v for k, v in full_inv.items() if k.endswith("_planks"))
            wood_eq = logs_n * 4 + planks_n
            cobble_n = full_inv.get("cobblestone", 0) + full_inv.get("cobbled_deepslate", 0)
            ingots_n = full_inv.get("iron_ingot", 0)
            diamonds_n = full_inv.get("diamond", 0)
            obsidian_n = full_inv.get("obsidian", 0)
            has_dpick = full_inv.get("diamond_pickaxe", 0) > 0
            has_shield = bool(ms.get("shield") or full_inv.get("shield", 0) > 0)
            has_iron_armor = bool(ms.get("iron_armor") or any(
                full_inv.get(k, 0) > 0 for k in (
                    "iron_chestplate", "iron_helmet", "iron_leggings", "iron_boots",
                    "diamond_chestplate", "diamond_helmet", "diamond_leggings", "diamond_boots",
                )
            ))
            has_bucket = bool(ms.get("bucket") or full_inv.get("bucket", 0) > 0 or
                              full_inv.get("water_bucket", 0) > 0 or full_inv.get("lava_bucket", 0))
            dim_name = str(player.get("dimension") or "overworld").lower()
            hp_val = player.get("health")
            y_val = center[1] if center is not None else None
            on_surface = is_on_surface(state["player"])
            phase = day_phase(player.get("time_of_day"))
            is_night = phase == "night"
            has_fuel = (full_inv.get("coal", 0) + full_inv.get("charcoal", 0)) >= 1 or wood_eq >= 4
            _raw_meats = ("beef", "porkchop", "mutton", "chicken", "rabbit")
            raw_meat_item = next((m for m in _raw_meats if full_inv.get(m, 0) > 0), None)
            total_food = int(ms.get("food_count") or 0) + sum(full_inv.get(m, 0) for m in _raw_meats)
            logs_nearby = False
            if on_surface and isinstance(blocks, dict):
                for bname, pts in blocks.items():
                    if not isinstance(bname, str) or not bname.endswith(("_log", "_stem")) or not isinstance(pts, list):
                        continue
                    for pt in pts:
                        if center is None:
                            logs_nearby = True
                            break
                        if isinstance(pt, (list, tuple)) and len(pt) >= 3:
                            if math.dist(center, pt[:3]) <= 20.0:
                                logs_nearby = True
                                break
                    if logs_nearby:
                        break
            nearby_animal = None
            if on_surface and isinstance(entities, list):
                best_ad = 24.1
                for ent in entities:
                    if not isinstance(ent, dict):
                        continue
                    ename = str(ent.get("name") or "").lower().removeprefix("minecraft:")
                    if ename not in ("cow", "pig", "sheep", "chicken"):
                        continue
                    ed = ent.get("dist") if isinstance(ent.get("dist"), (int, float)) else ent.get("distance")
                    if ed is None and center is not None and isinstance(ent.get("pos"), (list, tuple)) and len(ent["pos"]) >= 3:
                        ed = math.dist(center, ent["pos"][:3])
                    ed = float(ed) if isinstance(ed, (int, float)) else 12.0
                    if ed < best_ad:
                        best_ad = ed
                        nearby_animal = ename
            nxt = None
            # P0: Safety guardrail (low HP -> eat or shelter)
            if isinstance(hp_val, (int, float)) and hp_val <= 8:
                if int(ms.get("food_count") or 0) > 0:
                    nxt = "consume_food"
                elif is_night or not on_surface:
                    nxt = "setup_shelter"
            # P1: Early game through iron_pickaxe (dynamic 8->16 log reserve + bounded surface hunt/explore)
            elif st_name == "initial_resources" and not ms.get("wood_pick"):
                nxt = "craft_chain(wooden_pickaxe)" if wood_eq >= 16 else "gather_block(any_log,count=8)"
            elif st_name == "stone_tools" and not ms.get("stone_pick"):
                nxt = "craft_chain(stone_pickaxe)" if cobble_n >= 3 else "gather_block(stone,count=6)"
            elif st_name == "mining" and ms.get("stone_pick") and on_surface and (
                    not ms.get("wood_reserve_ok") or (wood_eq < 64 and logs_nearby)):
                nxt = "gather_block(any_log,count=8)"
            elif st_name == "mining" and ms.get("stone_pick") and ms.get("wood_reserve_ok") and not ms.get("iron_pick"):
                if on_surface and phase == "day" and total_food < 3:
                    if nearby_animal:
                        nxt = f"combat_engage(attack,{nearby_animal})"
                    elif step_idx <= 45:
                        nxt = "explore_move(distance=16)"
                    else:
                        nxt = "mine_down(target_y=16,steps=10)"
                else:
                    nxt = "mine_down(target_y=16,steps=10)"
            elif st_name == "iron_development" and full_inv.get("raw_iron", 0) >= 3:
                nxt = "smelt_item(raw_iron)" if has_fuel else "gather_block(coal_ore,count=4)"
            elif st_name == "iron_development" and ingots_n >= 3 and not ms.get("iron_pick"):
                nxt = "craft_chain(iron_pickaxe)"
            elif raw_meat_item and has_fuel and ms.get("furnace") and st_name not in ("return_surface", "escape_terrain") and (
                    ms.get("iron_pick") or full_inv.get("raw_iron", 0) < 3):
                nxt = f"smelt_item({raw_meat_item})"
            # P4: Nether mainline
            elif "nether" in dim_name and st_name not in ("return_surface", "escape_terrain"):
                if has_dpick and "minecraft:nether/obtain_ancient_debris" not in completed:
                    if y_val is not None and y_val > 20:
                        nxt = "mine_down(target_y=15,steps=10)"
                    else:
                        nxt = "gather_block(ancient_debris,count=1)"
            # P2 & P3: Post-iron_pickaxe survivability, diamond layer, obsidian, enchanting & nether portal
            elif ms.get("iron_pick") and st_name not in ("return_surface", "escape_terrain"):
                if not has_shield and ingots_n >= 1 and wood_eq >= 6:
                    nxt = "craft_chain(shield)"
                elif not has_iron_armor and ingots_n >= 8:
                    nxt = "craft_chain(iron_chestplate)"
                elif not has_iron_armor and ingots_n >= 5:
                    nxt = "craft_chain(iron_helmet)"
                elif not has_iron_armor and ingots_n >= 4:
                    nxt = "craft_chain(iron_boots)"
                elif not has_bucket and ingots_n >= 3:
                    nxt = "craft_chain(bucket)"
                elif diamonds_n >= 3 and not has_dpick:
                    nxt = "craft_chain(diamond_pickaxe)"
                elif diamonds_n >= 4 and "minecraft:story/shiny_gear" not in completed and full_inv.get("diamond_boots", 0) == 0:
                    nxt = "craft_chain(diamond_boots)"
                elif (has_shield or has_iron_armor) and not has_dpick and diamonds_n < 3:
                    if y_val is not None and y_val > -50:
                        nxt = "mine_down(target_y=-58,steps=10)"
                    else:
                        nxt = "gather_block(diamond_ore,count=4)"
                elif has_dpick and obsidian_n < 14 and "minecraft:story/enter_the_nether" not in completed:
                    nxt = "gather_block(obsidian,count=10)"
                elif obsidian_n >= 4 and diamonds_n >= 2 and full_inv.get("book", 0) >= 1 and "minecraft:story/enchant_item" not in completed:
                    nxt = "craft_chain(enchanting_table)"
                elif obsidian_n >= 10 and full_inv.get("flint_and_steel", 0) == 0 and "minecraft:story/enter_the_nether" not in completed:
                    nxt = "craft_chain(flint_and_steel)"
            slim_pg = {
                "stage": st_name,
                "goal": pg.get("current_goal"),
                "milestones": ms,
            }
            # Advisory only: a known ore is more relevant than a search depth.
            iron = next((name for name in ("iron_ore", "deepslate_iron_ore")
                         if blocks.get(name) or state["nearby"].get("discovered_ores", {}).get(name)), None)
            if st_name == "mining" and ms.get("stone_pick") and iron and (nxt is None or nxt.startswith("mine_down(")):
                nxt = f"gather_block({iron},count=3)"
            diamond = next((name for name in ("diamond_ore", "deepslate_diamond_ore")
                            if blocks.get(name) or state["nearby"].get("discovered_ores", {}).get(name)), None)
            if diamond and ms.get("iron_pick") and (nxt is None or nxt.startswith("mine_down(")):
                nxt = f"gather_block({diamond},count=3)"
            if nxt is None or nxt.startswith("mine_down(") or (nxt.startswith("gather_block(diamond_ore") and not diamond):
                # A nearby known vein is a useful alternative to blind prospecting.
                options = [(name, info) for name, info in state["nearby"].get("ore_rel", {}).items()
                           if info["tool_ok"] and info["dist"] <= 6]
                if options:
                    name, _ = min(options, key=lambda item: ("diamond_ore" not in item[0], item[1]["dist"]))
                    nxt = f"gather_block({name},count=4)"
            # Tool facts are advisory; do not block rescue or other mining.
            can_harvest_diamond = bool(best_tool(full_inv, "diamond_ore"))
            remaining_picks = state.get("pickaxe_uses_left", {})
            if not can_harvest_diamond and (st_name in ("mining", "iron_development", "achievements") or any(not x["tool_ok"] for x in state["nearby"].get("ore_rel",{}).values())):
                slim_pg["tool_note"] = "No iron-tier pick: cannot collect diamond/gold/redstone/emerald; replenish tools and fuel before diamond prospecting."
                if nxt and ("diamond_ore" in nxt or "target_y=-58" in nxt):
                    nxt = "craft_chain(iron_pickaxe)" if ingots_n >= 3 and (full_inv.get("stick",0)>=2 or wood_eq>=2) else ("smelt_item(raw_iron,count=3)" if full_inv.get("raw_iron",0)>=3 and has_fuel else "obtain iron_pickaxe materials and fuel")
            elif remaining_picks and not any(v > 20 for k,v in remaining_picks.items() if k in ("iron_pickaxe","diamond_pickaxe","netherite_pickaxe")) and any(k in remaining_picks for k in ("iron_pickaxe","diamond_pickaxe","netherite_pickaxe")):
                slim_pg["tool_note"] = "High-tier pick nearly worn out; conserve it for ores and plan replacement."
            if nxt:
                slim_pg["next"] = nxt
            state["progression_guide"] = slim_pg
        sp = build_spatial_view(mc, raw, center, blocks, entities, probe=hasattr(mc, "base"))
        if isinstance(sp, dict):
            vert = sp.get("vertical") if isinstance(sp.get("vertical"), dict) else {}
            card = sp.get("cardinal") if isinstance(sp.get("cardinal"), dict) else {}
            uf = str(vert.get("underfoot") or "")
            cliffs = sum(1 for v in card.values() if isinstance(v, str) and v.startswith("drop_cliff"))
            elevated_wood_trap = bool(
                vert.get("on_canopy")
                or (uf.endswith(("_log", "_stem", "_wood", "_planks")) and cliffs >= 2)
            )
            if elevated_wood_trap and center is not None:
                pg_out = state.get("progression_guide")
                if isinstance(pg_out, dict) and pg_out.get("next") not in ("consume_food", "setup_shelter"):
                    fx, fy, fz = math.floor(center[0]), math.floor(center[1]), math.floor(center[2])
                    pg_out["next"] = f"interact_world(dig,pos=[{fx},{fy - 1},{fz}])"
            # Strip repeated static legends & verbose prose to preserve inventory/recent_steps budget
            if isinstance(sp.get("map_5x5"), dict):
                sp["map_5x5"].pop("legend", None)
            if isinstance(sp.get("local_3d"), dict):
                sp["local_3d"].pop("legend", None)
            if isinstance(sp.get("vertical"), dict):
                sp["vertical"].pop("surface_hint", None)
            if isinstance(sp.get("local_edit_hints"), dict) and len(sp["local_edit_hints"]) > 2:
                sp["local_edit_hints"] = dict(list(sp["local_edit_hints"].items())[:2])
        state["spatial"] = sp
        record_observation(mc, dim, raw.get("visible_blocks"), shaft)
        wm = compact_summary(mc, dim, center)
        if isinstance(wm, dict):
            slim_wm = {}
            for k, v in wm.items():
                if not v:
                    continue
                if k == "main_shaft" and isinstance(v, dict):
                    slim_wm[k] = {sk: v[sk] for sk in ("entry_pos", "deepest_pos", "entry_distance") if sk in v}
                elif isinstance(v, list):
                    slim_wm[k] = v[:3]
                else:
                    slim_wm[k] = v
            state["world_memory"] = slim_wm
        return _fit_budget(state, max_chars=3100)
    return _fit_budget(state)
