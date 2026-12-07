"""V4 Layer-2 world skills: movement, combat, interaction and discovery.

Each public skill is bounded, uses the official API through mc.call, and
returns the frozen SkillResult schema even after API errors or interruption.
"""
from __future__ import annotations

import math
import random
import re
import time

from .block_physics import is_canopy, is_hazard, is_passable, is_supportive
from .resource_eval import DRY_PASSABLE, observed_material
from .reflex import (stable_water_stand, _trusted_oxygen, FOODS, HOSTILE_NAMES, SHORE_FREE, best_melee, hostile_entities,
                     item_counts, nearby_entities, retreat_target)
from .reachability import cache_for
from .schema import normalize_error
from .mining import ascend_staircase, escape_protected, ESCAPE_ROCK, ESCAPE_SOIL, PICKS
from .cave_water import FILLERS
from .terrain import is_underground, ascent_target, terrain_state, surface_reached
from .shaft_route import return_targets, shaft_for, verify_shaft_stance
from .shaft_rejoin import try_shaft_rejoin
from .voxel_cache import voxels_for
from .world_ops import pos3 as _pos3


# Re-exports in legacy entry modules preserve old import paths.
from .world_runtime import (
    _Execution,
    _SURVIVAL_SKILL_INTERRUPTS,
    _Interrupted,
    _MiningWorldClient,
    _SAFE_INTERRUPTS,
    _error,
    _move_result,
    _moved,
    _number,
)
from .nav import (
    NAV_ATTEMPTS,
    NAV_BLOCKED,
    NAV_SECONDS,
    NAV_SEGMENT,
    NAV_SEGMENTS,
    NAV_UNKNOWN,
    _DIRECTIONS,
    _DRY_DESCENT_REOBSERVE,
    _NAV_GROUND,
    _WATER_PASSABLE,
    _dry_open_once,
    _dry_segment,
    _local_open,
    _nav_candidates,
    _nav_center,
    _nav_distance,
    _nav_ground,
    _nav_remaining,
    _nav_walk,
    _navigate,
    _vertical_escape,
)
from .water_escape import (
    _WATER_DIGS,
    _WATER_FALLING,
    _WATER_PLACES,
    _WATER_PROBES,
    _WATER_TRIALS,
    _swim_ashore,
)
from .combat import (
    _HUNT_ANIMALS,
    _HUNT_LOOT,
    _WEAPON_DAMAGE,
    _attack_chase_position,
    _hunt_loot_name,
    _hunting_weapon,
    _pick_target,
    combat_engage,
)
from .world_interact import (
    _CONTAINERS,
    _VALUABLES,
    _find_container,
    _recover_corpse,
    _useful,
    interact_world,
    scan_surroundings,
)


# All limits are per invocation, not per final landmark.


# Local water recovery: observation and real, normal game actions only.


def _ascent_outcome(result: dict, requested_steps) -> dict:
    """Normalize verified upward progress without conflating it with completion."""
    if not isinstance(result, dict) or "ok" not in result:
        return result
    progress = dict(result.get("progress") or {})
    requested = max(1, math.ceil(requested_steps)) if _number(requested_steps) else 6
    climbed = max(0, progress.get("climbed") or 0, progress.get("steps_completed") or 0)
    surfaced = progress.get("surface_reached") is True or progress.get("escaped") is True
    completed = surfaced or climbed >= requested
    status = "completed" if completed else ("partial" if result.get("ok") else "blocked")
    progress.update(status=status, partial=status == "partial",
                    requested_steps=requested,
                    remaining_steps=0 if completed else max(0, math.ceil(requested - climbed)))
    result["progress"] = progress
    return result


def _navigation_outcome(result: dict) -> dict:
    """Expose the same completion contract for horizontal and water movement."""
    if not isinstance(result, dict) or "ok" not in result:
        return result
    progress = dict(result.get("progress") or {})
    completed = progress.get("reached") is True or progress.get("escaped") is True
    status = "completed" if completed else ("partial" if result["ok"] else "blocked")
    progress["status"] = status
    progress["partial"] = status == "partial"
    result["progress"] = progress
    return result


def explore_move(mc, obs: dict, args: dict, *, reflex_cb=None) -> dict:
    ex = _Execution(mc, "explore_move", reflex_cb, interrupt_kinds=_SURVIVAL_SKILL_INTERRUPTS)
    try:
        if not isinstance(args, dict):
            return ex.end(False, error="invalid_args")
        initial = (obs.get("player") or {})
        initial_pos = initial.get("pos")
        cache = cache_for(mc,initial_pos)
        dim=initial.get("dimension")
        if _pos3(initial_pos) and (initial.get("in_water") is True or
                initial.get("submerged") is True or cache.water_active):
            goal=cache.navigation_goal(dim)
            if goal is not None:
                goal["status"]="interrupted"
            return _navigation_outcome(_swim_ashore(ex,obs,initial_pos))
        if args.get("direction")=="up":
            # The model explicitly chose to ascend: a verified self-built
            # roof needs its existing reversible exit executor, not A*.
            from .shelter import emerge_emergency
            emerged=emerge_emergency(ex,mc,obs,allow_night=True)
            if emerged is not None:
                return _ascent_outcome(emerged, args.get("steps", args.get("distance", 6)))
        if args.get("direction") == "resume":
            goal=cache.navigation_goal(dim)
            if not goal:
                return ex.end(False,error="no_navigation_target")
            tx,ty,tz=goal["target"]
            args={"x":tx,"z":tz,**({"y":ty} if ty is not None else {})}
        goal=None
        if _number(args.get("x")) and _number(args.get("z")):
            y=args.get("y")
            if "y" in args and (not _number(y) or not -64<=y<=320):
                return ex.end(False,error="invalid_target_y")
            goal=cache.set_navigation([_nav_center(args["x"]),y,_nav_center(args["z"])],dim)
        y = None
        if _number(args.get("x")) and _number(args.get("z")):
            x, z = float(args["x"]), float(args["z"])
            if "y" in args:
                if not _number(args["y"]) or not -64 <= args["y"] <= 320:
                    return ex.end(False,error="invalid_target_y")
                y=float(args["y"])
        else:
            heading = args.get("direction")
            if heading == "up":
                # A chosen ascent can need several verified stair cuts; do
                # not fragment it at the ordinary 20-second travel budget.
                ex.nav_seconds = 32
                pos = (obs.get("player") or {}).get("pos")
                if not _pos3(pos):
                    return ex.end(False, error="unknown_position")
                steps = args.get("steps", args.get("distance", 6))
                if not _number(steps) or not 0 < steps <= 64:
                    return ex.end(False, error="invalid_distance")
                # Persisted routes are landmarks, not a free movement
                # guarantee. Check current support/clearance before reuse.
                verify_shaft_stance(mc, pos, dim, ex)
                from .trail_memory import trail_for
                targets = trail_for(mc).breadcrumb_return_hops(pos, max_hops=6)
                if not targets:
                    targets = return_targets(mc, pos)
                route_error = None
                if targets:
                    origin=pos
                    for target in targets[:NAV_SEGMENTS]:
                        endpoint,route_error,verified,route_status=_nav_walk(ex,pos,target,dim)
                        if not verified or route_error in NAV_UNKNOWN or route_error=="dimension_changed":
                            return _ascent_outcome(ex.end(False,{"navigation_status":"unknown",
                                                "shaft_return_failure":route_error},route_error or "movement_unverified"), steps)
                        pos=endpoint
                        if route_status.get("in_water"):
                            return _ascent_outcome(ex.end(False,{"to":pos,"still_in_water":True},"hazard_detected"), steps)
                        if route_error or math.dist(endpoint,target)>1.75:
                            route_error=route_error or "shaft_waypoint_unreached"
                            break
                    if (route_error in NAV_BLOCKED and math.dist(origin,pos)<.75
                            and len(targets)>1 and _nav_remaining(ex)>=4):
                        alternate=targets[1]
                        if math.hypot(pos[0]-alternate[0],pos[2]-alternate[2])<=12 and abs(pos[1]-alternate[1])<=6:
                            endpoint,alt_error,verified,alt_status=_nav_walk(ex,pos,alternate,dim,seconds=5)
                            if not verified or alt_error in NAV_UNKNOWN:
                                return _ascent_outcome(ex.end(False,{"navigation_status":"unknown"},alt_error or "movement_unverified"), steps)
                            if alt_status.get("in_water"):
                                return _ascent_outcome(ex.end(False,{"to":endpoint,"still_in_water":True},"hazard_detected"), steps)
                            pos=endpoint
                            route_error=alt_error or (None if math.dist(pos,alternate)<=1.75 else "shaft_waypoint_unreached")
                    entry=targets[-1]
                    reached=(math.dist(pos,entry)<=1.5 and abs(pos[1]-entry[1])<=.6)
                    if reached:
                        terrain=terrain_state(mc,{"player":{**initial,"pos":pos}},probe=True)
                        surface=surface_reached(terrain)
                        # The entrance itself was observed on the surface previously.
                        if (surface is None and pos[1]>=origin[1]-.25 and
                                (shaft_for(mc) or {}).get("surface_entry")):
                            surface=True
                        emerged=surface is True
                        delta_y=pos[1]-origin[1]
                        progress={"shaft_return":True,"entry_pos":entry,
                                  "shaft_entry_reached":True,"to":pos,
                                  "climbed":max(0,delta_y),
                                  "surface_reached":surface,"escaped":surface,
                                  "reached":emerged}
                        # Reaching a saved *underground* shaft entrance below
                        # the start is not progress for an explicit ascent.
                        if not emerged and delta_y<-.25:
                            progress.update(navigation_status="blocked",
                                            detail="shaft_return_no_ascent_progress",
                                            moved=_moved(origin,pos),
                                            entry_distance_reduced=round(
                                                math.dist(origin,entry)-math.dist(pos,entry),3))
                            recovery=try_shaft_rejoin(
                                ex,mc,obs,pos,targets,reflex_cb,route_error)
                            if recovery is not None:
                                return _ascent_outcome(recovery,steps)
                            return _ascent_outcome(ex.end(False,progress,"blocked_or_unreachable"), steps)
                        progress["navigation_status"]="reached" if emerged else "progress"
                        return _ascent_outcome(ex.end(True,progress), steps)
                    if math.dist(origin,pos)>=.75:
                        climbed=pos[1]-origin[1]
                        entry_gain=math.dist(origin,entry)-math.dist(pos,entry)
                        # Mere sideways displacement (or a downhill detour)
                        # is not evidence of progress for an explicit ascent.
                        # Measure progress against the verified surface entry.
                        progress={"shaft_return":True,"entry_pos":entry,"to":pos,
                                  "moved":_moved(origin,pos),"climbed":max(0,climbed),
                                  "entry_distance_reduced":round(entry_gain,3),
                                  "surface_reached":None,"escaped":None,"reached":False,
                                  "shaft_return_failure":route_error}
                        if climbed >= 0.8:
                            progress["navigation_status"] = "progress"
                            return _ascent_outcome(ex.end(True, progress), steps)
                        progress.update(navigation_status="blocked",
                                        detail="shaft_return_no_ascent_progress")
                        recovery=try_shaft_rejoin(
                            ex,mc,obs,pos,targets,reflex_cb,route_error)
                        if recovery is not None:
                            return _ascent_outcome(recovery,steps)
                        return _ascent_outcome(ex.end(False,progress,"blocked_or_unreachable"), steps)
                    updated=ex.call("/status",method="GET").get("pos")
                    if _pos3(updated):
                        pos=updated
                    if route_error in NAV_BLOCKED and _nav_remaining(ex)>=4:
                        recovery=_navigate(ex,{**obs,"player":{**initial,"pos":pos}},
                                           [_nav_center(target[0]),target[1],_nav_center(target[2])])
                        rp=recovery["progress"]
                        # A waypoint can be "reached" within navigation tolerance
                        # without any actual displacement. Do not present that as
                        # shaft-return progress to the model.
                        if (recovery["ok"] and _pos3(rp.get("to")) and
                                math.dist(origin, rp["to"]) >= .75 and
                                (rp["to"][1] - origin[1]) >= 0.8):
                            rp.update(shaft_return=True,entry_pos=entry,surface_reached=None,
                                      reached=False,navigation_status="progress")
                            return _ascent_outcome(recovery, steps)
                        if rp.get("navigation_status")=="unknown":
                            return _ascent_outcome(recovery, steps)
                        if _pos3(rp.get("to")):
                            pos=rp["to"]
                    # No displacement at all also needs the physical stair
                    # rejoin; otherwise the generic vertical probe can repeat
                    # the same failed /move_to indefinitely.
                    if route_error:
                        rejoin=try_shaft_rejoin(
                            ex,mc,obs,pos,targets,reflex_cb,route_error)
                        if rejoin is not None:
                            return _ascent_outcome(rejoin,steps)
                if _nav_remaining(ex)<1:
                    return _ascent_outcome(ex.end(False,{"navigation_status":"unknown"},"navigation_budget"), steps)
                # A* can take a long downward detour to reach the same X/Z
                # two blocks higher (official step 31: y=77 -> y=65).
                # If the actual headroom is solid, use our existing bounded
                # local stair executor instead of an obstructed /move_to.
                overhead=ex.call("/get_block",{"pos":[math.floor(pos[0]),
                    math.floor(pos[1])+2,math.floor(pos[2])]}).get("name")
                if overhead and not is_passable(overhead):
                    end=pos
                else:
                    try:
                        out = ex.call("/move_to", {"x": pos[0], "y": math.floor(pos[1]) + 2,
                                                  "z": pos[2], "range": 1,
                                                  "allow_partial": True,
                                                  "timeout":max(1000,min(8000,int(_nav_remaining(ex)*1000)))})
                    except Exception as exc:
                        if _error(exc) not in NAV_BLOCKED:
                            raise
                        status=ex.call("/status",method="GET")
                        if status.get("busy") or status.get("ready") is False or status.get("in_water"):
                            return _ascent_outcome(ex.end(False,{"navigation_status":"unknown"},_error(exc)), steps)
                        out={"pos":status.get("pos")}
                    end = out.get("pos")
                climbed = end[1] - pos[1] if _pos3(end) else 0
                if climbed < 1:
                    if _pos3(end):
                        pos = end
                    else:
                        actual = ex.call("/status", method="GET").get("pos")
                        if _pos3(actual):
                            pos = actual
                    # Phase 2: check prefetched 16^3 section voxels for an existing dry walkable uphill exit first
                    try:
                        from .local_pathfinder import find_highest_walkable
                        vcache = voxels_for(mc)
                        vcache.prefetch_sections(pos, radius_blocks=5)
                        hi = find_highest_walkable(vcache, pos, min_gain=2, max_expansions=240, max_range=12)
                        if hi is not None and _nav_remaining(ex) >= 4:
                            endpoint, hi_err, hi_ok, hi_st = _nav_walk(ex, pos, [hi[0] + 0.5, hi[1], hi[2] + 0.5], dim, seconds=5)
                            if hi_ok and _pos3(endpoint) and not hi_st.get("in_water") and (endpoint[1] - pos[1]) >= 1.0:
                                return _ascent_outcome(ex.end(True, {
                                    "to": endpoint, "climbed": round(endpoint[1] - pos[1], 3),
                                    "local_3d_ascent": True, "navigation_status": "progress",
                                }), steps)
                    except Exception:
                        pass
                    shaft_dir = (shaft_for(mc) or {}).get("direction")
                    prefer_dir = ((-int(shaft_dir[0]), -int(shaft_dir[1]))
                                  if isinstance(shaft_dir, (list, tuple)) and len(shaft_dir) == 2 else None)
                    dug = ascend_staircase(
                        _MiningWorldClient(ex), pos, ascent_target(mc,pos,steps), item_counts(obs),
                        cache_for(mc, pos), reflex_cb,
                        max_steps=min(8, int(math.ceil(steps))), underground=is_underground(initial),
                        allow_hand_dig=True, hand_soil_only=True,
                        protected=lambda p:escape_protected(mc,p), deadline=ex.started+ex.nav_seconds,
                        prefer_dir=prefer_dir)
                    # Tier-3 last-resort: if truly trapped underground without a pickaxe and
                    # Tier-1/2 + soil-only ascent failed with need_better_tool, allow bare-hand
                    # rock breaking (1-2 steps per call) so the bot is never permanently soft-locked.
                    counts_now = item_counts(obs)
                    has_any_pick = any(k.endswith("_pickaxe") and v > 0 for k, v in counts_now.items())
                    if (not dug.get("ok") and
                            (dug.get("error") == "need_better_tool" or
                             (not has_any_pick and dug.get("error") in {"blocked_or_unreachable", "upward_path_blocked"})) and
                            is_underground(initial) and _nav_remaining(ex) >= 5):
                        dug = ascend_staircase(
                            _MiningWorldClient(ex), pos, ascent_target(mc, pos, min(3, steps)),
                            counts_now, cache_for(mc, pos), reflex_cb,
                            max_steps=3, underground=True,
                            allow_hand_dig=True, hand_soil_only=False,
                            protected=lambda p: escape_protected(mc, p),
                            deadline=ex.started + ex.nav_seconds,
                            prefer_dir=prefer_dir)
                    if dug.get("error") in {"entered_water_abort", "hazard_water_or_lava_ahead"}:
                        status=ex.call("/status",method="GET")
                        if _pos3(status.get("pos")) and (status.get("in_water") or status.get("submerged")):
                            return _navigation_outcome(_swim_ashore(ex,{**obs,"player":status},status["pos"]))
                    if not dug.get("ok") and dug.get("error") in {"blocked_or_unreachable","upward_path_blocked","path_not_found","need_better_tool"}:
                        actual=ex.call("/status",method="GET").get("pos")
                        if _pos3(actual):
                            vertical=_vertical_escape(ex,obs,actual,max_steps=3)
                            if vertical:
                                # A failed upward placement may still have
                                # changed the roof. Preserve verified cuts
                                # even when the climb remains incomplete.
                                if vertical.get("ok"):
                                    dug.update(vertical)
                                    dug["error"]=None
                                else:
                                    for key in ("dug_blocks","dug_positions","placement_error"):
                                        if vertical.get(key):
                                            dug[key]=vertical[key]
                                    dug["error"]=vertical.get("error") or dug.get("error")
                    if route_error:
                        dug["shaft_return_failure"] = route_error
                    dug["climbed"] = max(0,dug.get("y_to",pos[1])-dug.get("y_from",pos[1]))
                    dug["escaped"] = None if dug.get("ok") else False
                    dug["surface_reached"] = None
                    if dug.get("ok"):
                        actual = ex.call("/status", method="GET")
                        if _pos3(actual.get("pos")):
                            t = terrain_state(mc, {"player":actual}, probe=True)
                            dug["terrain"] = t["state"]
                            dug["surface_reached"] = surface_reached(t)
                    return _ascent_outcome(ex.end(dug["ok"], dug, dug["error"]), steps)
                detail = {"climbed":climbed,"to":end,"escaped":None,"surface_reached":None}
                if climbed >= 1:
                    t = terrain_state(mc, {"player":{**initial,"pos":end}}, probe=True)
                    detail.update(terrain=t["state"],surface_reached=surface_reached(t))
                return _ascent_outcome(ex.end(climbed >= 1, detail, None if climbed >= 1 else "upward_path_blocked"), steps)
            if heading == "random":
                heading = random.choice(tuple(_DIRECTIONS))
            if heading not in _DIRECTIONS:
                return ex.end(False, error="invalid_direction")
            pos = (obs.get("player") or {}).get("pos")
            if not _pos3(pos):
                return ex.end(False, error="unknown_position")
            distance = args.get("distance", args.get("steps", 24))
            if not _number(distance) or not 0 < distance <= 128:
                return ex.end(False, error="invalid_distance")
            dx, dz = _DIRECTIONS[heading]
            x, z = pos[0] + dx * distance, pos[2] + dz * distance
        if goal is not None:
            goal["attempts"]+=1
        result=_navigate(ex,obs,[_nav_center(x),y,_nav_center(z)])
        if goal is not None:
            p=result["progress"]
            goal["status"]=p.get("navigation_status","unknown")
            if p.get("reached") or p.get("movement_error")=="dimension_changed":
                cache.navigation=None
            else:
                best=goal.get("best_distance")
                before=p.get("distance_before")
                after=p.get("distance_after")
                if best is None and _number(before):
                    best=before
                    goal["best_distance"]=before
                if _number(best) and _number(after) and best-after>=.75:
                    goal["best_distance"]=after
                    goal["no_progress_attempts"]=0
                elif goal["status"] not in ("unknown","interrupted","deferred"):
                    goal["no_progress_attempts"]+=1
                if goal["status"]=="blocked":
                    goal["failed_attempts"]+=1
        return _navigation_outcome(result)
    except _Interrupted:
        if "goal" in locals() and goal is not None:
            goal["status"]="interrupted"
        return ex.end(False, {"navigation_status":"interrupted"}, "interrupted_by_danger")
    except Exception as exc:
        return ex.end(False, error=_error(exc))


WORLD_SKILLS = {"explore_move": explore_move, "combat_engage": combat_engage,
                "interact_world": interact_world, "scan_surroundings": scan_surroundings}
