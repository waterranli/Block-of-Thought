"""V5 combat: extracted Layer-2 execution logic."""
from __future__ import annotations

import re
import time

from .reflex import (
    HOSTILE_NAMES, best_melee, hostile_entities, item_counts, nearby_entities,
    retreat_target
)
from .reachability import cache_for
from .world_ops import pos3 as _pos3


# Re-exports in legacy entry modules preserve old import paths.
from .world_runtime import (
    _Execution,
    _SURVIVAL_SKILL_INTERRUPTS,
    _Interrupted,
    _error,
    _move_result,
    _moved,
    _number,
)

_HUNT_ANIMALS = frozenset({"sheep", "cow", "pig", "chicken", "rabbit", "mooshroom"})

_HUNT_LOOT = frozenset({"beef", "porkchop", "mutton", "chicken", "rabbit",
                        "raw_beef", "raw_porkchop", "raw_mutton", "raw_chicken",
                        "raw_rabbit", "leather", "rabbit_hide"})

_WEAPON_DAMAGE = {"netherite_axe": 10, "diamond_axe": 9, "iron_axe": 9,
                  "stone_axe": 9, "netherite_sword": 8, "golden_axe": 7,
                  "wooden_axe": 7, "diamond_sword": 7, "iron_sword": 6,
                  "stone_sword": 5, "golden_sword": 4, "wooden_sword": 4}

def _hunting_weapon(items):
    return max((k for k in _WEAPON_DAMAGE if items.get(k, 0) > 0),
               key=lambda k: (_WEAPON_DAMAGE[k], k.endswith("_axe")), default=None)

def _hunt_loot_name(value):
    name = str(value or "").removeprefix("minecraft:")
    name = re.sub(r"x[0-9]+$", "", name)
    return name if name in _HUNT_LOOT or name.endswith("_wool") else None

def _pick_target(obs: dict, args: dict, blocked_ids=frozenset()):
    entities = nearby_entities(obs)
    eid = args.get("entity_id", args.get("target_id"))
    name = next((args[key] for key in ("target_name", "entity_name", "target", "target_type")
                 if isinstance(args.get(key), str) and args[key]), None)
    if eid is not None and type(eid) is not int:
        return None
    if name is not None:
        name = name.removeprefix("minecraft:").lower()
    candidates = []
    for e in entities:
        if e.get("id") in blocked_ids:
            continue
        if eid is not None and e.get("id") != eid:
            continue
        entity_name = str(e.get("name") or "").removeprefix("minecraft:")
        hostile = e.get("type") == "hostile" or entity_name in HOSTILE_NAMES
        animal = entity_name in _HUNT_ANIMALS
        if name and name not in (entity_name, "hostile" if hostile else "animal" if animal else ""):
            continue
        if not (hostile or animal):
            continue  # Never attack players, villagers or arbitrary passive mobs.
        candidates.append(e)
    return min(candidates, key=lambda e: e.get("dist") if _number(e.get("dist")) else 999, default=None)

def _attack_chase_position(ex, obs, target_dist, progress):
    """Verify where a remote /attack pursuit actually left the player."""
    origin=(obs.get("player") or {}).get("pos")
    if not _pos3(origin) or not _number(target_dist) or target_dist<=4.5:
        return progress  # Nearby melee does not need a second status round trip.
    try:
        position=ex.call("/status",method="GET").get("pos")
        if _pos3(position):
            progress.update(**{"from":origin,"to":position,
                               "moved":_moved(origin,position),
                               "vertical_change":round(position[1]-origin[1],2)})
        else:
            progress["position_unverified"]=True
    except _Interrupted:
        raise
    except Exception:
        progress["position_unverified"]=True
    return progress

def combat_engage(mc, obs: dict, args: dict, *, reflex_cb=None) -> dict:
    ex = _Execution(mc, "combat_engage", reflex_cb, interrupt_kinds=_SURVIVAL_SKILL_INTERRUPTS)
    try:
        if not isinstance(args, dict):
            return ex.end(False, error="invalid_args")
        mode = args.get("mode", "attack")
        if mode not in {"attack", "flee"}:
            return ex.end(False, error="invalid_mode")
        cooldowns = cache_for(mc, (obs.get("player") or {}).get("pos"))
        requested = args.get("entity_id", args.get("target_id"))
        if (mode == "attack" and type(requested) is int and
                cooldowns.entity_blocked(requested)):
            return ex.end(False, {"entity_id": requested},
                          "entity_unreachable_cooldown")
        target = _pick_target(obs, args, cooldowns.active_entities() if mode == "attack" else frozenset())
        if target is None and mode == "attack" and hasattr(mc, "base"):
            # CompactState includes animals out to 24 blocks, whereas the usual
            # raw observation contains only 18. Resolve a fresh live ID.
            try:
                live = ex.call("/get_entities", {"radius": 24,
                          "types": list(sorted(_HUNT_ANIMALS))}).get("entities") or []
                target = _pick_target({"nearby_entities": live}, args,
                                      cooldowns.active_entities())
            except _Interrupted:
                raise
            except Exception:
                pass
        mobs = hostile_entities(obs, 20)
        name = str((target or {}).get("name") or "").removeprefix("minecraft:")
        animal = name in _HUNT_ANIMALS
        if mode == "flee":
            threats = [target] if target else mobs
            if not threats:
                return ex.end(False, error="no_visible_threat")
            destination = retreat_target(obs, threats)
            if destination is None:
                return ex.end(False, error="unknown_position")
            result = _move_result(ex, obs, destination, {
                "mode": "flee", "reason": "explicit_flee"})
            # Normal flee must make actual progress, not just receive an API ack.
            if result["ok"] and result["progress"].get("moved", 0) < 1:
                result = ex.end(False, result["progress"], "no_retreat_progress")
            return result
        if target is None:
            if type(requested) is int:
                cooldowns.mark_entity(requested, ttl=60)
            return ex.end(False, {"entity_id": requested} if type(requested) is int else {},
                          "target_not_visible")
        eid = target.get("id")
        if type(eid) is not int:
            return ex.end(False, error="missing_entity_id")
        items = item_counts(obs)
        held = (obs.get("player") or {}).get("held")
        held_name = held.get("name") if isinstance(held, dict) else held
        dist = target.get("dist")
        animal = str(target.get("name") or "").removeprefix("minecraft:") in _HUNT_ANIMALS
        if not animal and _number(dist) and dist > 8 and (
            (items.get("bow", 0) > 0 and items.get("arrow", 0) > 0) or
            (items.get("crossbow", 0) > 0 and
             (items.get("arrow", 0) > 0 or items.get("firework_rocket", 0) > 0))
        ):
            ranged = "bow" if items.get("bow", 0) else "crossbow"
            if held_name != ranged:
                ex.call("/equip", {"item": ranged, "slot": "hand"})
            out = ex.call("/shoot", {"entity_id": eid, "weapon": ranged, "charge_ms": 1100})
            success = out.get("fired") is True
            return ex.end(success, {"target": target.get("name"), "entity_id": eid,
                                    "mode": "shoot", "fired": success},
                          None if success else "shot_unverified")
        weapon = (_hunting_weapon(items) if animal else best_melee(items))
        if weapon and weapon != held_name:
            ex.call("/equip", {"item": weapon, "slot": "hand"})
        # For distant animals (>4.5m), approach first so the /attack timeout is
        # spent landing hits instead of burning 8s just climbing up to the mob.
        approached = False
        if animal and _number(dist) and dist > 4.5:
            try:
                ex.call("/move_to", {"entity_id": eid, "range": 2.5,
                                     "allow_partial": True, "timeout": 8000})
                approached = True
            except _Interrupted:
                raise
            except Exception:
                pass
        # Let the API choose vanilla attack cooldown per weapon (axe differs
        # substantially from sword); fixed 650ms would weaken axe attacks.
        try:
            out = ex.call("/attack", {"entity_id": eid,
                                      "max_hits": 4 if animal else 3,
                                      "timeout": 8000 if animal else 4500})
        except _Interrupted:
            raise
        except Exception as exc:
            reason = str(exc) if isinstance(exc, ValueError) else _error(exc)
            if reason in {"blocked_by_wall", "out_of_reach", "no_such_entity",
                          "target_not_visible", "timeout_unknown_outcome"}:
                cooldowns.mark_entity(eid, ttl=60)
            return ex.end(False,_attack_chase_position(
                ex,obs,dist,{"entity_id":eid}),reason)
        hits = out.get("hits")
        # The API's `hits` counter increments on bot.attack() *attempts*;
        # it does not acknowledge actual damage. A live target is therefore
        # never a completed melee engagement, even after multiple swings.
        rounds = 1
        stop_reason = None
        rounds_limit = 2 if animal else 3
        while (out.get("killed") is not True and _number(hits) and hits > 0
               and rounds < rounds_limit and time.monotonic() - ex.started < 14):
            # Preserve the tactical survival cap. Do not spend another attack
            # round when the fresh server state shows danger or low health.
            try:
                state = ex.call("/status", method="GET")
            except _Interrupted:
                raise
            except Exception:
                stop_reason = "safety_status_unavailable"
                break
            if (state.get("alive") is False or state.get("in_water") or
                    state.get("submerged") or state.get("in_lava") or
                    (_number(state.get("health")) and state["health"] <= 6)):
                stop_reason = "unsafe_to_continue"
                break
            try:
                follow = ex.call("/attack", {"entity_id": eid,
                                             "max_hits": 4 if animal else 3,
                                             "timeout": 6000 if animal else 4500})
            except _Interrupted:
                raise
            except Exception as exc:
                stop_reason = _error(exc)
                break
            rounds += 1
            if _number(follow.get("hits")):
                hits += follow["hits"]
            if follow.get("killed") is True:
                out = {**out, "killed": True}
            if not _number(follow.get("hits")) or follow.get("hits") <= 0:
                stop_reason = "no_further_attack"
                break
        success = out.get("killed") is True
        chase_pos = _attack_chase_position(ex, obs, dist, {})
        if not success and hits == 0:
            # Do not blacklist an animal for 60s when we genuinely closed
            # significant ground toward it; let the next turn finish the kill.
            if not (animal and _number(chase_pos.get("moved")) and chase_pos["moved"] >= 2.5):
                cooldowns.mark_entity(eid, ttl=60)
        loot = {}
        if animal:
            # Entity loot has to be physically picked up; attack's inventory
            # field is not a verified inventory delta.
            try:
                drops = ex.call("/get_entities", {"radius": 6, "types": ["item"]}).get("entities") or []
            except _Interrupted:
                raise
            except Exception:
                drops = []
            for drop in drops[:8]:
                if not isinstance(drop, dict) or not _hunt_loot_name(drop.get("item")):
                    continue
                if type(drop.get("id")) is not int:
                    continue
                try:
                    ex.call("/move_to", {"entity_id": drop["id"], "range": 0.5,
                                         "allow_partial": True, "timeout": 5000})
                except _Interrupted:
                    raise
                except Exception:
                    continue  # Do not retry an uncertain move.
            try:
                current = item_counts({"inventory": ex.call("/inventory", method="GET").get("items") or []})
                loot = {name: n-items.get(name, 0) for name, n in current.items()
                        if n > items.get(name, 0) and _hunt_loot_name(name)}
            except _Interrupted:
                raise
            except Exception:
                pass
        prog = {"target": target.get("name"), "entity_id": eid,
                "mode": "attack", "hits": hits, "weapon": weapon,
                "hits_attempted": hits, "attack_rounds": rounds,
                "engaged": bool(_number(hits) and hits > 0),
                "status": "completed" if success else "partial" if hits else "blocked",
                "killed": success, "loot": loot}
        if stop_reason:
            prog["stop_reason"] = stop_reason
        if approached:
            prog["approached"] = True
        prog.update(chase_pos)
        return ex.end(success, prog, None if success else
                      "target_alive" if hits else "attack_unverified")
    except _Interrupted:
        return ex.end(False, error="interrupted_by_danger")
    except Exception as exc:
        return ex.end(False, error=_error(exc))
