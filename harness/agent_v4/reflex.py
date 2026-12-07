"""Fast deterministic safety reactions using only ordinary Minecraft APIs.

No LLM, operator commands, blind mutation retries, or episode termination.
Both raw teacher observations and B1 CompactState are accepted.
"""
from __future__ import annotations

import math
import time

from .reachability import cache_for
from .threats import assess_threats
from .terrain import shore_height


HOSTILE_NAMES = frozenset({
    "blaze", "bogged", "breeze", "cave_spider", "creeper", "drowned",
    "endermite", "evoker", "ghast", "guardian", "hoglin", "husk",
    "magma_cube", "phantom", "piglin_brute", "pillager", "ravager",
    "shulker", "silverfish", "skeleton", "slime", "spider", "stray",
    "vex", "vindicator", "warden", "witch", "wither_skeleton",
    "zoglin", "zombie", "zombie_villager", "zombified_piglin",
})
MATERIAL_RANK = {"leather": 1, "golden": 2, "chainmail": 3, "iron": 4,
                 "diamond": 5, "netherite": 6, "turtle": 2}
ARMOR_SLOTS = {"_helmet": ("head", "head"), "_chestplate": ("chest", "torso"),
               "_leggings": ("legs", "legs"), "_boots": ("feet", "feet")}
FOODS = ("cooked_beef", "cooked_porkchop", "cooked_mutton", "cooked_chicken",
         "cooked_rabbit", "baked_potato", "bread", "cooked_salmon",
         "cooked_cod", "golden_carrot", "carrot", "apple", "potato",
         "melon_slice", "sweet_berries", "dried_kelp", "rotten_flesh")
# Distinct from prepared food reserves used for mining readiness: safe raw
# meat/fish is a physiological fallback when injured and no cooked food exists.
SAFE_RAW_FOODS = ("beef", "porkchop", "mutton", "rabbit", "salmon", "cod")
WEAPON_MATERIALS = ("netherite", "diamond", "iron", "stone", "golden", "wooden")
SHORE_FREE = frozenset({"air", "cave_air", "void_air", "short_grass",
                        "tall_grass", "fern", "large_fern", "dead_bush",
                        "leaf_litter"})


def item_counts(obs: dict) -> dict[str, int]:
    raw = obs.get("inventory") or {}
    if isinstance(raw, dict):
        items = raw.get("items", []) if "items" in raw and isinstance(raw["items"], list) else raw
        if isinstance(items, dict):
            return {str(k): int(v) for k, v in items.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0}
    else:
        items = raw
    counts: dict[str, int] = {}
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            counts[item["name"]] = counts.get(item["name"], 0) + max(0, int(item.get("count") or 0))
    return counts


def nearby_entities(obs: dict) -> list[dict]:
    raw = obs.get("nearby_entities")
    if raw is None:
        raw = (obs.get("nearby") or {}).get("entities", [])
    return [e for e in raw if isinstance(e, dict)] if isinstance(raw, list) else []


def hostile_entities(obs: dict, radius: float = 6) -> list[dict]:
    entities = nearby_entities(obs)
    p = obs.get("player") or {}
    nearest = p.get("nearest_hostile")
    if isinstance(nearest, dict) and not any(e.get("id") == nearest.get("id") for e in entities):
        entities.append(nearest)
    result = []
    for e in entities:
        name = str(e.get("name") or "").removeprefix("minecraft:")
        if e.get("type") != "hostile" and name not in HOSTILE_NAMES:
            continue
        dist = e.get("dist")
        if isinstance(dist, (int, float)) and math.isfinite(dist) and 0 <= dist <= radius:
            result.append(e)
    return sorted(result, key=lambda e: e["dist"])


_WEAPON_COOLDOWN_MS = {
    "wooden_axe": 1250, "stone_axe": 1250, "copper_axe": 1250,
    "iron_axe": 1111, "diamond_axe": 1000, "netherite_axe": 1000, "golden_axe": 1000,
    "trident": 909, "mace": 1667,
}
# Minecraft melee reach is about 3 blocks. /attack may pathfind to a distant
# target, so automatic reflex hits need a small contact-range tolerance only.
_MELEE_REFLEX_REACH = 3.5


def weapon_attack_interval_ms(weapon: str | None) -> int:
    """Return full-charge Minecraft 1.21 melee cooldown (min 500ms for i-frames)."""
    if not isinstance(weapon, str) or not weapon:
        return 500
    name = weapon.removeprefix("minecraft:")
    if name in _WEAPON_COOLDOWN_MS:
        return _WEAPON_COOLDOWN_MS[name]
    if name.endswith("_sword"):
        return 625
    if name.endswith("_pickaxe"):
        return 833
    if name.endswith("_shovel"):
        return 1000
    return 500


def best_melee(counts: dict) -> str | None:
    """Prefer swords, then axes, then pickaxes, with higher material first."""
    for category in ("sword", "axe", "pickaxe"):
        for material in WEAPON_MATERIALS:
            name = f"{material}_{category}"
            if counts.get(name, 0) > 0:
                return name
    return None


def night_unarmed_unarmored(obs: dict) -> bool:
    """Nighttime respawn guard; pickaxes are not defensive melee weapons."""
    player = obs.get("player") or {}
    tod = player.get("time_of_day")
    if type(tod) not in (int, float) or not math.isfinite(tod) or tod < 13000:
        return False
    counts = item_counts(obs)
    if any(n > 0 and k.endswith(("_sword", "_axe")) for k, n in counts.items()):
        return False
    equipment = obs.get("equipment") or {}
    armor = equipment.get("armor") or player.get("armor") or {}
    pieces = armor.values() if isinstance(armor, dict) else armor if isinstance(armor, list) else []
    return not any(_armor_name(piece) for piece in pieces)


def _valid_pos(pos) -> bool:
    return (isinstance(pos, (tuple, list)) and len(pos) == 3 and
            all(isinstance(x, (int, float)) and not isinstance(x, bool)
                and math.isfinite(x) for x in pos))


def retreat_target(obs: dict, hazards: list[dict], distance: float = 10) -> dict | None:
    """Move horizontally away from observed mobs; fall back to current heading.

    This cannot certify unknown terrain safe. The API pathfinder must decide
    reachability, and a partial move remains an honest partial move.
    """
    player = obs.get("player") or {}
    pos = player.get("pos")
    if not _valid_pos(pos):
        return None
    vx = vz = 0.0
    for e in hazards:
        enemy_pos = e.get("pos")
        if _valid_pos(enemy_pos):
            dx, dz = pos[0] - enemy_pos[0], pos[2] - enemy_pos[2]
            scale = max(1.0, math.hypot(dx, dz))
            vx += dx / scale
            vz += dz / scale
    if math.hypot(vx, vz) < 0.01:
        yaw = player.get("yaw")
        if not isinstance(yaw, (float, int)) or not math.isfinite(yaw):
            yaw = 0.0
        vx, vz = -math.sin(yaw), math.cos(yaw)
    length = max(math.hypot(vx, vz), 1e-6)
    return {"x": round(pos[0] + distance * vx / length, 2),
            "z": round(pos[2] + distance * vz / length, 2),
            "range": 2, "allow_partial": True, "timeout": 6000}


def _terrain_checked_retreat(mc, obs, hazards):
    """Avoid known water/lava and empty footing in an emergency retreat.

    Only a few public point queries are allowed; unknown terrain still falls
    back to the ordinary pathfinder rather than leaving the bot with a mob.
    """
    direct = retreat_target(obs, hazards, distance=8)
    player = obs.get("player") or {}
    pos = player.get("pos")
    if direct is None or not _valid_pos(pos):
        return direct
    if player.get("in_water") or player.get("submerged"):
        # Retreating blindly eight blocks through water escaped the mob but
        # stranded an empty-handed Bot offshore. Favor a *verified* dry bank
        # that does not move closer to the observed attacker.
        try:
            found=(mc.call("/find_blocks",{"types":["grass_block","sand","dirt"],
                                           "radius":16,"limit":64}).get("result") or {}).get("blocks") or []
            sites=[b["pos"] for b in found if isinstance(b,dict) and _valid_pos(b.get("pos"))
                   and shore_height(pos,b["pos"]) and
                   math.hypot(pos[0]-b["pos"][0],pos[2]-b["pos"][2])<=14]
            sites.sort(key=lambda p:math.hypot(pos[0]-p[0],pos[2]-p[2]))
            for site in sites[:8]:
                x,y,z=map(math.floor,site)
                feet=(mc.call("/get_block",{"pos":[x,y+1,z]}).get("result") or {}).get("name")
                head=(mc.call("/get_block",{"pos":[x,y+2,z]}).get("result") or {}).get("name")
                if feet not in SHORE_FREE or head not in SHORE_FREE:
                    continue
                if hazards and any(_valid_pos(e.get("pos")) and
                        math.hypot(site[0]-e["pos"][0],site[2]-e["pos"][2]) <
                        math.hypot(pos[0]-e["pos"][0],pos[2]-e["pos"][2])-.5
                        for e in hazards):
                    continue
                return {"x":x+.5,"z":z+.5,"range":2,
                        "allow_partial":True,"timeout":6000}
        except Exception:
            pass
        # No confirmed dry bank: do not blindly push swimmer deeper offshore.
        return None
    vx, vz = direct["x"] - pos[0], direct["z"] - pos[2]
    c = .7071067811865476
    candidates = [direct]
    for sign in (1,-1):
        candidates.append({**direct, "x": round(pos[0] + c * (vx - sign * vz), 2),
                           "z": round(pos[2] + c * (vz + sign * vx), 2)})
    wet = {"water", "flowing_water", "lava", "flowing_lava"}
    for candidate in candidates:
        x, y, z = math.floor(candidate["x"]), math.floor(pos[1]), math.floor(candidate["z"])
        try:
            floor = (mc.call("/get_block", {"pos": [x, y-1, z]}).get("result") or {}).get("name")
            feet = (mc.call("/get_block", {"pos": [x, y, z]}).get("result") or {}).get("name")
        except Exception:
            return direct
        if floor and floor not in wet|SHORE_FREE and feet and feet not in wet:
            return candidate
    # Check short fallback: reject KNOWN wet/lava/empty footing, allow unknown terrain.
    short = retreat_target(obs, hazards, distance=4)
    if short is not None:
        sx, sy, sz = math.floor(short["x"]), math.floor(pos[1]), math.floor(short["z"])
        try:
            s_floor = (mc.call("/get_block", {"pos": [sx, sy - 1, sz]}).get("result") or {}).get("name")
            s_feet = (mc.call("/get_block", {"pos": [sx, sy, sz]}).get("result") or {}).get("name")
            known_bad = (s_floor in wet) or (s_feet in wet)
            if not known_bad:
                return short
        except Exception:
            return short
    return None


def _armor_name(value):
    return value.get("name") if isinstance(value, dict) else value if isinstance(value, str) else None


def _armor_rank(name: str | None) -> int:
    if not isinstance(name, str):
        return 0
    return next((rank for material, rank in MATERIAL_RANK.items()
                 if name.startswith(material + "_")), 0)


class ReflexController:
    """Single bounded, non-fatal safety tick, returning (observation, events)."""

    def __init__(self, *, refresh: bool = True):
        self.refresh = refresh
        self._water_posture_owned = False
        self._submerged_since = None
        self._last_range_notice = (None, 0.0)

    def tick(self, mc, obs: dict, *, water_managed=False) -> tuple[dict, list[dict]]:
        events: list[dict] = []
        if not isinstance(obs, dict):
            return {}, [{"kind": "invalid_observation", "ok": False,
                         "error": "invalid_observation"}]
        player = obs.get("player") or {}
        if player.get("alive") is False or player.get("ready") is False:
            return obs, [{"kind": "reflex_deferred_not_ready", "ok": True}]
        counts = item_counts(obs)

        def act(kind: str, path: str, body: dict, **details) -> bool:
            try:
                payload = mc.call(path, body)
                if isinstance(payload, dict) and payload.get("ok") is False:
                    error = payload.get("error")
                    raise ValueError(str(error.get("code") if isinstance(error, dict) else error))
                if kind == "hostile_retreat":
                    finish = (payload.get("result") or {}).get("pos")
                    start = player.get("pos")
                    if (_valid_pos(finish) and _valid_pos(start) and
                            math.hypot(finish[0]-start[0], finish[2]-start[2]) < 1):
                        raise ValueError("no_retreat_progress")
                # An accepted right-click is not proof that water was placed.
                if kind == "fire_water":
                    result = payload.get("result") if isinstance(payload, dict) else None
                    if not isinstance(result, dict) or result.get("changed") is not True:
                        raise ValueError("water_not_placed")
                events.append({"kind": kind, "ok": True, "action": path, **details})
                return True
            except Exception as exc:  # includes ServiceError and transport failures
                events.append({"kind": kind, "ok": False, "action": path,
                               "error": str(getattr(exc, "code", None) or
                                            (str(exc) if isinstance(exc, ValueError) else type(exc).__name__)),
                               **details})
                return False

        def retreat(kind: str, mobs: list[dict]) -> None:
            # Fire retreat without nearby enemies benefits from water and must
            # not spend six extra API queries avoiding it. Probe hostile escape.
            target = (_terrain_checked_retreat(mc, obs, mobs) if mobs else
                      retreat_target(obs, mobs))
            if target is None:
                events.append({"kind": kind, "ok": False, "error": "unknown_position"})
                return
            if counts.get("shield", 0) > 0:
                act("shield_guard", "/posture", {"shield": True})
            if act(kind, "/move_to", target, target=[target["x"], target["z"]]):
                return
            if events[-1].get("error") not in {
                    "path_not_found", "no_path", "interrupted", "timeout",
                    "no_retreat_progress", "target_unreachable", "blocked_or_unreachable"}:
                return
            # An uncertain long move may already have happened: reobserve
            # before any short fallback, and never act while respawning.
            close_dist = mobs[0].get("dist") if mobs else None
            if not isinstance(close_dist, (int, float)) or close_dist >= 3:
                return
            try:
                status = mc.call("/status", method="GET").get("result") or {}
                if status.get("alive") is not True or status.get("ready") is not True:
                    events.append({"kind": "retreat_deferred_not_ready", "ok": True})
                    return
                now, before = status.get("pos"), player.get("pos")
                if not _valid_pos(now):
                    return
                if _valid_pos(before) and math.hypot(now[0]-before[0], now[2]-before[2]) >= 2:
                    events.append({"kind": "retreat_already_moved", "ok": True})
                    return
                updated = {**obs, "player": {**player, "pos": now}}
                for distance in (8, 6):
                    short = retreat_target(updated, mobs, distance=distance)
                    x, y, z = math.floor(short["x"]), math.floor(now[1]), math.floor(short["z"])
                    cells = [(mc.call("/get_block", {"pos": [x, y + dy, z]})
                              .get("result") or {}).get("name") for dy in (-1, 0, 1)]
                    if (cells[0] and cells[0] not in SHORE_FREE and
                            not any(v in {"water", "flowing_water", "lava", "flowing_lava"} for v in cells)
                            and cells[1] in SHORE_FREE and cells[2] in SHORE_FREE):
                        if act(kind + "_short", "/move_to", short,
                               target=[short["x"], short["z"]], distance=distance):
                            return
                # If the direct retreat is blocked, probe two short lateral
                # escapes rather than repeatedly running into the same mob.
                away = retreat_target(updated, mobs, distance=4)
                vx, vz = away["x"] - now[0], away["z"] - now[2]
                for sign in (-1, 1):
                    side = {"x": round(now[0] - sign*vz, 2),
                            "z": round(now[2] + sign*vx, 2),
                            "range": 2, "allow_partial": True, "timeout": 4500}
                    x, y, z = math.floor(side["x"]), math.floor(now[1]), math.floor(side["z"])
                    cells = [(mc.call("/get_block", {"pos": [x, y+dy, z]})
                              .get("result") or {}).get("name") for dy in (-1, 0, 1)]
                    if (cells[0] and cells[0] not in SHORE_FREE and
                            cells[1] in SHORE_FREE and cells[2] in SHORE_FREE and
                            not any(v in {"water", "flowing_water", "lava", "flowing_lava"}
                                    for v in cells)):
                        if act(kind + "_side", "/move_to", side,
                               target=[side["x"], side["z"]]):
                            return
                events.append({"kind": "retreat_short_no_clear_target", "ok": False})
            except Exception as exc:
                events.append({"kind": "retreat_short_probe_failed", "ok": False,
                               "error": str(getattr(exc, "code", None) or type(exc).__name__)[:90]})

        # Immediate survival hazards precede optional equipment improvements.
        in_water = player.get("in_water") is True
        submerged = player.get("submerged") is True
        # Floating at the surface is not a drowning interrupt. The runner
        # maintains buoyancy; interrupt pathfinding only for real submersion.
        oxygen = _trusted_oxygen(player)
        now_mono = time.monotonic()
        if submerged:
            if self._submerged_since is None:
                self._submerged_since = now_mono
        else:
            self._submerged_since = None
        submerged_s = (now_mono - self._submerged_since) if self._submerged_since is not None else 0.0
        # Genuine drowning risk: trusted low air (<=10/20), or sustained submersion (>=2s) with unknown air.
        # Brief 1-tick surface bobbing only enables buoyancy without interrupting active movement.
        overhead_blocked = False
        if submerged and oxygen is None and not water_managed:
            pos_sub = player.get("pos")
            if _valid_pos(pos_sub):
                sx, sy, sz = (math.floor(v) for v in pos_sub)
                try:
                    ov = (mc.call("/get_block", {"pos": [sx, sy + 2, sz]}).get("result") or {}).get("name")
                except Exception:
                    ov = None
                overhead_blocked = bool(ov and ov not in {"water", "flowing_water", "air", "cave_air", "void_air"})
        if oxygen is not None:
            water_danger = (in_water or submerged) and oxygen <= 10
        else:
            water_danger = submerged and (submerged_s >= 2.0 or overhead_blocked)
        if submerged and not water_danger and not water_managed and not self._water_posture_owned:
            if act("water_float_enabled", "/posture", {"jump": True}):
                self._water_posture_owned = True
        if water_danger and not water_managed:
            if act("drowning_rescue", "/posture", {"jump": True}):
                self._water_posture_owned = True
            pos = player.get("pos")
            if _valid_pos(pos):
                x, y, z = (math.floor(v) for v in pos)
                try:
                    overhead = (mc.call("/get_block", {"pos": [x, y + 2, z]}).get("result") or {}).get("name")
                except Exception:
                    overhead = None
                if overhead and overhead not in {
                        "water", "flowing_water", "air", "cave_air", "void_air"}:
                    act("drowning_lateral_swim", "/control",
                        {"forward": True, "jump": True, "ms": 1200})
                # Prefer verified dry land instead of staying beneath a roof.
                try:
                    blocks = (mc.call("/find_blocks", {
                        "types": ["grass_block", "sand"],
                        "radius": 16, "limit": 128}).get("result") or {}).get("blocks") or []
                except Exception:
                    blocks = []
                for block in blocks:
                    site = block.get("pos") if isinstance(block, dict) else None
                    # Prefer locally reachable banks irrespective of world height.
                    if not shore_height(player.get("pos"), site):
                        continue
                    try:
                        head = (mc.call("/get_block", {"pos": [
                            site[0], site[1] + 1, site[2]]}).get("result") or {}).get("name")
                        upper = (mc.call("/get_block", {"pos": [
                            site[0], site[1] + 2, site[2]]}).get("result") or {}).get("name")
                    except Exception:
                        continue
                    if head in SHORE_FREE and upper in SHORE_FREE:
                        act("drowning_shore_escape", "/move_to", {
                            "x": site[0], "y": site[1] + 1, "z": site[2],
                            "range": 1, "allow_partial": True, "timeout": 6000})
                        break
        elif self._water_posture_owned and player.get("on_ground") is True and not in_water:
            if act("water_float_released", "/posture", {}):
                self._water_posture_owned = False
        if player.get("in_lava") is True or player.get("on_fire") is True:
            pos = player.get("pos")
            has_water = counts.get("water_bucket", 0) > 0
            in_nether = str(player.get("dimension", "")).endswith("the_nether")
            cooled = False
            if has_water and not in_nether and _valid_pos(pos):
                # API needs a supporting block, not the bot's occupied feet cell.
                floor = [math.floor(pos[0]), math.floor(pos[1]) - 1, math.floor(pos[2])]
                cooled = act("fire_water", "/interact", {"pos": floor, "item": "water_bucket"})
            if not cooled:
                retreat("fire_retreat", hostile_entities(obs, 12))

        threat = assess_threats(mc, obs)
        obs["_agent_v4_threats"] = threat
        close = threat["immediate_hostiles"]
        if threat["recent_hurt"] and not close:
            events.append({"kind": "recent_hurt_alert", "ok": True,
                           "detail": "recent damage without exposed hostile"})
        if close:
            health = player.get("health")
            armed = any(counts.get(k, 0) > 0 and k.endswith(("_sword", "_axe"))
                        for k in counts)
            armor = (obs.get("equipment") or {}).get("armor") or player.get("armor") or {}
            pieces = armor.values() if isinstance(armor, dict) else armor if isinstance(armor, list) else []
            unprotected = not armed and not any(_armor_name(piece) for piece in pieces)
            critical = (not isinstance(health, (int, float)) or health <= 10 or
                        len(close) > 2 or unprotected or night_unarmed_unarmored(obs) or
                        any(str(e.get("name", "")).removeprefix("minecraft:") == "creeper"
                            for e in close))
            if critical:
                retreat("hostile_retreat", close)
            else:
                target = close[0]
                distance = target.get("dist")
                if type(distance) not in (int, float) or not math.isfinite(distance):
                    origin, enemy = player.get("pos"), target.get("pos")
                    distance = math.dist(origin, enemy) if _valid_pos(origin) and _valid_pos(enemy) else None
                if distance is None or distance > _MELEE_REFLEX_REACH:
                    # Ranged visibility is a threat fact, not permission for
                    # Layer-1 to chase a skeleton across open terrain. The
                    # model can still choose combat_engage(attack) itself.
                    # Do not flood every reflex tick with the same harmless
                    # informational event; a new target remains observable.
                    signature = (target.get("id"), target.get("name"))
                    last_signature, last_at = self._last_range_notice
                    now = time.monotonic()
                    if signature != last_signature or now - last_at >= 5:
                        events.append({"kind": "hostile_outside_melee_reach", "ok": True,
                                       "target": target.get("name"), "dist": distance})
                        self._last_range_notice = (signature, now)
                else:
                    weapon = best_melee(counts)
                    held = _armor_name(player.get("held"))
                    if weapon and held != weapon:
                        act("equip_weapon", "/equip", {"item": weapon, "slot": "hand"}, item=weapon)
                    if type(target.get("id")) is int:
                        if cache_for(mc, player.get("pos")).entity_blocked(target["id"]):
                            events.append({"kind": "hostile_unreachable_skipped", "ok": True,
                                           "entity_id": target["id"]})
                        else:
                            interval_ms = weapon_attack_interval_ms(weapon or held)
                            act("hostile_attack", "/attack",
                                {"entity_id": target["id"], "max_hits": 2, "interval_ms": interval_ms},
                                target=target.get("name"))
                    else:
                        events.append({"kind": "hostile_attack", "ok": False, "error": "missing_entity_id"})

        food = player.get("food")
        health = player.get("health")
        should_eat = ((isinstance(food, (int, float)) and food <= 14) or
                      (isinstance(food, (int, float)) and food < 20 and
                       isinstance(health, (int, float)) and health <= 14))
        # Do not pause in front of an imminent enemy or while burning/drowning.
        danger = bool(close or threat["recent_hurt"] or
                      player.get("in_lava") or player.get("on_fire") or
                      water_danger)
        if should_eat and not danger:
            food_item = next((x for x in (*FOODS, *SAFE_RAW_FOODS)
                              if counts.get(x, 0) > 0), None)
            if food_item:
                if act("equip_food", "/equip", {"item": food_item, "slot": "hand"}, item=food_item):
                    act("auto_eat", "/use_item", {"item": food_item}, item=food_item)

        if not danger:
            equipment = obs.get("equipment") or {}
            worn = equipment.get("armor") or {}
            if isinstance(worn, list):
                worn = {}
            compact_armor = player.get("armor") or []
            for suffix, (obs_slot, api_slot) in ARMOR_SLOTS.items():
                current = _armor_name(worn.get(obs_slot)) if isinstance(worn, dict) else None
                if current is None and isinstance(compact_armor, list):
                    current = next((x for x in compact_armor if isinstance(x, str)
                                    and x.endswith(suffix)), None)
                candidates = [name for name in counts if name.endswith(suffix)]
                best = max(candidates, key=_armor_rank, default=None)
                if best and _armor_rank(best) > _armor_rank(current):
                    act("equip_armor", "/equip", {"item": best, "slot": api_slot},
                        item=best, slot=api_slot)

        if events and self.refresh:
            # Never blindly retry an unknown mutation; only re-read facts.
            try:
                status = mc.call("/status", method="GET").get("result") or {}
                if isinstance(status, dict) and status:
                    obs = dict(obs)
                    obs["player"] = {**player, **status}
            except Exception as exc:
                events.append({"kind": "refresh_status", "ok": False,
                               "error": str(getattr(exc, "code", None) or type(exc).__name__)})
            try:
                inventory = mc.call("/inventory", method="GET").get("result") or {}
                if isinstance(inventory, dict) and "items" in inventory:
                    obs = dict(obs)
                    if isinstance(obs.get("inventory"), dict):
                        obs["inventory"] = item_counts({"inventory": inventory["items"]})
                    else:
                        obs["inventory"] = inventory["items"]
                    obs["equipment"] = {"armor": inventory.get("armor") or {},
                                        "held": inventory.get("held"),
                                        "offhand": inventory.get("offhand")}
            except Exception as exc:
                events.append({"kind": "refresh_inventory", "ok": False,
                               "error": str(getattr(exc, "code", None) or type(exc).__name__)})
        return obs, events



def stable_water_stand(client, status):
    """Return verified support of a grounded, breathing player (two samples)."""
    from .mining import ESCAPE_SUPPORT
    def grounded(p):
        return (p.get("on_ground") is True and p.get("in_water") is False and
                p.get("submerged") is False and not p.get("in_lava") and
                p.get("alive") is not False and p.get("ready") is not False and
                not p.get("busy") and _valid_pos(p.get("pos")))
    if not grounded(status):
        return None
    try:
        pos=status["pos"]
        q=tuple(math.floor(v) for v in (pos[0],pos[1]-.05,pos[2]))
        name=(client.call("/get_block",{"pos":list(q)}).get("result") or {}).get("name")
        if not (name in ESCAPE_SUPPORT|{"red_sand","clay","moss_block","bedrock"} or
                isinstance(name,str) and name.endswith(("_planks","_log"))):
            return None
        # Release persistent jump only after the first real dry supported
        # landing; otherwise the next physics tick may launch another jump.
        if status.get("jumping") is True:
            client.call("/posture",{})
        time.sleep(.12)
        after=(client.call("/status",method="GET").get("result") or {})
        if grounded(after) and math.dist(pos,after["pos"])<.35:
            q2=tuple(math.floor(v) for v in (after["pos"][0],after["pos"][1]-.05,after["pos"][2]))
            if q2==q:
                return q
    except Exception:
        return None
    return None


def _water_code(exc):
    return str(getattr(exc, "code", None) or type(exc).__name__)


def _trusted_oxygen(status):
    """Original upstream API can report foreign entities' 384/396/400 air."""
    oxygen = status.get("oxygen")
    if (status.get("oxygen_valid") is False or type(oxygen) not in (int, float)
            or not math.isfinite(oxygen) or not 0 <= oxygen <= 20):
        return None
    return oxygen


def _critical_or_unknown_air(status, submerged_seconds=0):
    """Only player-range air is actionable; invalid air uses a time fallback."""
    oxygen = _trusted_oxygen(status)
    return (oxygen is not None and oxygen <= 10) or (
        oxygen is None and submerged_seconds >= 3)


class WaterSafetyMixin:
    """The one active water-control implementation for the runner.

    Surface water only enables buoyancy; path interruption requires submersion.
    """

    def water_rescue(self, status):
        """Keep buoyancy active across movement actions using /posture.

        Unlike temporary /control(jump), /posture(jump=true) persists across
        pathfinder steps and is explicitly documented to prevent sinking.
        """
        if not isinstance(status, dict):
            return status, []
        events = []
        in_water = status.get("in_water") is True or status.get("submerged") is True
        cache=cache_for(self.mc)
        if not in_water:
            if self._water_posture or cache.water_active:
                support=stable_water_stand(self.mc,status)
                if support is not None:
                    try:
                        if self._water_posture:
                            if status.get("jumping") is not True:
                                self.mc.call("/posture", {})
                            self._water_posture = False
                            events.append({"kind": "water_float_released", "ok": True})
                        if support not in cache.water_supports:
                            cache.water_active=False
                            cache.water_supports.clear()
                        self._water_escape_turn=0
                    except Exception as exc:
                        events.append({"kind":"water_float_released","ok":False,
                                       "error":_water_code(exc)})
            return status, events
        cache.water_active=True
        if not self._water_posture:
            try:
                self.mc.call("/posture", {"jump": True})
                self._water_posture = True
                events.append({"kind": "water_float_enabled", "ok": True,
                               "action": "/posture"})
            except Exception as exc:
                events.append({"kind": "water_float_enabled", "ok": False,
                               "error": _water_code(exc)})
                return status, events
        if status.get("submerged") is not True and not (
                status.get("in_water") is True and
                _trusted_oxygen(status) is not None and _trusted_oxygen(status) <= 10):
            return status, events
        # Persistent jump buoyancy needs physical game ticks to lift the Bot.
        for attempt in range(30):
            if status.get("alive") is False or status.get("ready") is False:
                break
            time.sleep(min(0.5, self.poll_s))
            try:
                status = self.status()
            except Exception as exc:
                events.append({"kind": "water_status_error", "ok": False,
                               "error": _water_code(exc)})
                break
            if status.get("submerged") is False:
                events.append({"kind": "drowning_rescue", "ok": True,
                               "action": "/posture", "ticks_waited": attempt + 1,
                               "oxygen_after": status.get("oxygen")})
                return status, events
            # Trusted player air is 0..20; invalid/missing data may be from
            # another entity. Surface promptly instead of waiting 15 seconds.
            if _critical_or_unknown_air(status, (attempt + 1) * 0.5):
                break
        events.append({"kind": "water_rescue_incomplete", "ok": False,
                       "oxygen": status.get("oxygen")})
        return status, events

    def emergency_swim(self, status):
        """Try a bounded manual lateral escape if buoyancy alone cannot surface.

        Unlike pathfinder, /control can swim through navigable water while the
        persistent jump posture keeps the Bot buoyant. Probe both body blocks
        before moving; never blindly swim into solid blocks or lava.
        """
        pos = status.get("pos") if isinstance(status, dict) else None
        if (not isinstance(pos, list) or len(pos) != 3 or
                not all(type(v) in (int, float) and math.isfinite(v) for v in pos)):
            return {"kind": "water_escape_skipped", "reason": "unknown_position"}
        self._water_escape_active = True
        try:
            # A real dry surface is preferable to random underwater motion.
            try:
                shore = (self.mc.call("/find_blocks", {
                    "types": ["grass_block", "sand"],
                    "radius": 16, "limit": 128}).get("result") or {}).get("blocks") or []
            except Exception:
                shore = []
            shortlist = shore[:32]
            offset = self._water_escape_turn % len(shortlist) if shortlist else 0
            candidates = shortlist[offset:] + shortlist[:offset]
            attempted_shores = 0
            verified_shores = []
            # At critically low air, a 6-second pathfinder trial can itself
            # exhaust the remaining breath. Go straight to manual swimming.
            critical_air = _critical_or_unknown_air(status)
            for block in ([] if critical_air else candidates):
                target = block.get("pos") if isinstance(block, dict) else None
                if not shore_height(pos,target):
                    continue
                try:
                    above = [(self.mc.call("/get_block", {"pos": [
                        target[0], target[1] + dy, target[2]]}).get("result") or {}).get("name")
                             for dy in (1, 2)]
                except Exception:
                    continue
                if not all(x in SHORE_FREE for x in above):
                    continue
                verified_shores.append(target)
                attempted_shores += 1
                try:
                    self.mc.call("/move_to", {"x": target[0],
                                              "y": target[1] + 1, "z": target[2],
                                              "range": 1, "allow_partial": True,
                                              "timeout": 6000})
                    landed = self.status()
                    if (landed.get("on_ground") is True and
                            landed.get("in_water") is False and
                            landed.get("submerged") is not True):
                        self.mc.call("/posture", {})
                        self._water_posture = False
                        return self.event("water_escape_reached_shore",
                                          destination=target)
                except Exception:
                    break  # Never repeat an ambiguous movement mutation.
                if attempted_shores >= 3:
                    break  # Bound pathfinder time; then swim laterally.
        finally:
            self._water_escape_active = False
        shore_vector = None
        if verified_shores:
            nearest = min(verified_shores, key=lambda p:
                          math.hypot(p[0]+0.5-pos[0], p[2]+0.5-pos[2]))
            vx, vz = nearest[0]+0.5-pos[0], nearest[2]+0.5-pos[2]
            length = math.hypot(vx, vz)
            if length > 0.25:
                shore_vector = (vx / length, vz / length)
        directions = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        directions = directions[self._water_escape_turn % 4:] + directions[:self._water_escape_turn % 4]
        self._water_escape_turn += 1
        passable = {"air", "cave_air", "void_air", "water", "bubble_column",
                    "kelp", "kelp_plant", "seagrass", "tall_seagrass"}
        options = []
        y = math.floor(pos[1])
        for dx, dz in directions:
            names = []
            for dy in (0, 1, 2):
                try:
                    b = self.mc.call("/get_block", {
                        "x": math.floor(pos[0] + dx * 2),
                        "y": y + dy, "z": math.floor(pos[2] + dz * 2)})
                    names.append((b.get("result") or {}).get("name"))
                except Exception:
                    break
            clear = len(names) == 3 and all(n in passable for n in names[:2])
            one_step_bank = (len(names) == 3 and
                             names[0] in {"grass_block", "sand", "dirt", "stone"} and
                             all(n in SHORE_FREE for n in names[1:]))
            if clear or one_step_bank:
                alignment = (dx*shore_vector[0] + dz*shore_vector[1]
                             if shore_vector else 0)
                options.append((-alignment, 0 if "air" in names else 1, dx, dz))
        if not options:
            return self.event("water_escape_blocked", pos=pos)
        _, _, dx, dz = min(options, key=lambda c: (c[0], c[1]) if shore_vector
                         else (c[1], 0))
        self._water_escape_active = True
        try:
            self.mc.call("/control", {"forward": True, "jump": True,
                                      "yaw": math.atan2(-dx, -dz), "ms": 2000})
            after = self.status()
            arrived = after.get("pos")
            if not isinstance(arrived, list) or len(arrived) != 3:
                arrived = pos
            distance = math.hypot(arrived[0]-pos[0], arrived[2]-pos[2])
            return self.event("water_escape_swim", moved=round(distance, 2),
                              direction=[dx, dz], oxygen=after.get("oxygen"),
                              submerged=after.get("submerged"))
        except Exception as exc:
            return self.event("water_escape_error", error=_water_code(exc),
                              direction=[dx, dz])
        finally:
            self._water_escape_active = False

    def monitor_water_tick(self, client, status=None):
        """Independent read-only polling while a blocking skill is moving.

        The regular reflex callback cannot run *during* a long /move_to. An
        isolated HTTP client watches oxygen every half second and interrupts
        a dangerous route before the 20-second air supply runs out.
        """
        if status is None:
            status = (client.call("/status", method="GET").get("result") or {})
        if status.get("alive") is not True or status.get("ready") is not True:
            self._water_posture = False
            self._water_route_stopped = False
            return
        if status.get("submerged") is not True:
            self._water_route_stopped = False
            self._submerged_since = None
        elif getattr(self, "_submerged_since", None) is None:
            self._submerged_since = time.monotonic()
        wet = status.get("in_water") is True or status.get("submerged") is True
        if not wet:
            if self._water_posture and stable_water_stand(client,status) is not None:
                if status.get("jumping") is not True:
                    client.call("/posture", {})
                self._water_posture = False
                self.event("water_float_released")
            return
        if not self._water_posture or status.get("jumping") is False:
            restored = self._water_posture
            client.call("/posture", {"jump": True})
            self._water_posture = True
            self.event("water_float_restored" if restored else
                       "water_float_enabled", source="monitor")
        oxygen = _trusted_oxygen(status)
        submerged_for = (time.monotonic() - self._submerged_since
                         if getattr(self, "_submerged_since", None) is not None else 0)
        danger = ((status.get("submerged") is True or
                   (status.get("in_water") is True and oxygen is not None and oxygen <= 10))
                  and _critical_or_unknown_air(status, submerged_for))
        if (status.get("submerged") is True and
                not self._water_escape_active and danger and status.get("busy")
                and not getattr(self, "_water_route_stopped", False)
                and time.monotonic()-self._last_water_stop >= 3):
            # Stop only an actively blocking action at critical air. Repeated
            # /stop while idle or breathing normally prevents safe surfacing.
            client.call("/stop", {})
            self._last_water_stop = time.monotonic()
            self._water_route_stopped = True
            self.event("water_route_interrupted", oxygen=oxygen,
                       action=status.get("busy"),
                       oxygen_valid=status.get("oxygen_valid") is True)

    def _water_watch_loop(self):
        # A separate requests.Session avoids cross-thread use of Minecraft.call.
        client = type(self.mc)(self.mc.base, token=self.mc.token)
        try:
            while not self._water_watch_stop.is_set():
                try:
                    client.token = self.mc.token
                    self.monitor_water_tick(client)
                except Exception as exc:
                    self.errors["water_monitor_" + _water_code(exc)] += 1
                self._water_watch_stop.wait(0.5)
        finally:
            client.session.close()
