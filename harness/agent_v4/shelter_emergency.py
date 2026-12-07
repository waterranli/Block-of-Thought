"""V5 shelter emergency: cohesive shelter operations."""
from __future__ import annotations

import math
import time
import json
import os
import tempfile
from pathlib import Path
from collections import Counter, deque

from .block_physics import is_removable, is_supportive
from .voxel_cache import voxels_for




def _shallow_two_block_plan(ex, mc, here, soil_mats, floor_mat, stock):
    """Unarmed 2-block dirt pit + 1 side-pillar + 1 roof dirt (self-funded from 2 dug dirt)."""
    from .mining import escape_protected
    x, y, z = here
    if not _night_solid(floor_mat):
        return None
    root = (x, y - 2, z)
    roof = (x, y, z)
    interior = {root, _shift(root, dy=1)}
    for q in sorted(_boundary(interior)):
        if q == roof:
            continue
        if not _night_solid(_read(mc, q, ex)):
            return None
    side = None
    for dx, dz in _NIGHT_DIRS.values():
        cand = (x + dx, y, z + dz)
        base = (x + dx, y - 1, z + dz)
        if (_night_solid(_read(mc, base, ex)) and
                _read(mc, cand, ex) in _NIGHT_AIR and
                not escape_protected(mc, cand)):
            side = cand
            break
    if side is None:
        return None
    plugs = [side, roof]
    cover = _cover_item(stock, 2)
    self_fund = False
    if not cover:
        soil_drops = sum(n in _REFUGE_DIRT_DROPS for n in soil_mats)
        if stock["dirt"] + soil_drops >= 2:
            cover = "dirt"
            self_fund = True
    if not cover:
        return None
    return {
        "phase": "sealing", "kind": "shaft",
        "pos": list(here), "root": list(root), "surface_y": y, "roof": list(roof),
        "cells": [list(root)], "partial": [], "sealed": False,
        "shaft": [[x, y - 1, z], [x, y - 2, z]],
        "materials": list(soil_mats), "tools": [None, None],
        "plugs": [list(q) for q in plugs], "exit_blocks": [list(roof)],
        "cover": cover, "self_fund": self_fund,
        "owned_plugs": {}, "pending_place": None, "failed_attempts": 0,
    }


def _refuge_plan(ex,mc,here,underground,stock):
    """Read a bounded safety envelope; never search hidden ore."""
    from .mining import escape_protected, escape_protection_reason
    from .skills_resource import _best_tool
    x,y,z=here
    root=tuple(here) if underground else (x,y-3,z)
    shaft=[] if underground else [[x,y-n,z] for n in (1,2,3)]
    # A preflighted vertical descent may remove its own footing; never cut a
    # verified main-shaft tread even as an emergency fallback.
    if not underground and (y<16 or any(
            escape_protection_reason(mc,q)=="verified_route_support" for q in shaft)):
        raise RuntimeError("emergency_site_protected")
    materials=[_block(ex,q) for q in shaft]
    # Reuse the shared physical facts for mineable, solid terrain instead of
    # treating ordinary pickaxe-cut stone as an impossible shaft. The existing
    # soil allowance remains; unfamiliar materials need a verified tool, so
    # gravity-affected loose blocks cannot enter via this fallback.
    if any(n not in _BURROW_GROUND and not (
            is_removable(n) and is_supportive(n,allow_canopy=False)
            and _best_tool(stock,n)) for n in materials):
        raise RuntimeError("emergency_shaft_not_diggable")
    tools=[]
    for idx_m, n in enumerate(materials):
        tool=_best_tool(stock,n)
        if n in ("stone","andesite","granite","diorite"):
            tool=tool or _best_tool(stock,"stone")
            if not tool:
                if (not underground and idx_m == 2 and len(materials) == 3 and
                        all(m in _REFUGE_DIRT_DROPS for m in materials[:2])):
                    shallow = _shallow_two_block_plan(ex, mc, here, materials[:2], n, stock)
                    if shallow is not None:
                        return shallow
                raise RuntimeError("emergency_tool_unavailable")
        tools.append(tool)
    interior={root,_shift(root,dy=1)}
    if underground and any(_read(mc,q,ex) not in _NIGHT_AIR|_NIGHT_LIGHT for q in interior):
        raise RuntimeError("emergency_stance_unverified")
    roof=_shift(root,dy=2)
    plugs=[]
    for q in sorted(_boundary(interior)):
        n=_read(mc,q,ex)
        if not underground and q==roof:
            plugs.append(q)
        elif _night_solid(n):
            continue
        elif (q[1] in (root[1],root[1]+1) and n in _NIGHT_AIR
                and not escape_protected(mc,q)):
            plugs.append(q)
        else:
            raise RuntimeError("emergency_boundary_unsafe")
    # For an underground pocket, permit a reversible, level two-high exit
    # only. Never seal a known shaft support or an unverified vertical hole.
    exits=[roof] if not underground else []
    if underground:
        for dx,dz in _NIGHT_DIRS.values():
            q=_shift(root,dx=dx,dz=dz)
            if q in plugs and _shift(q,dy=1) in plugs and _night_solid(_read(mc,_shift(q,dy=-1),ex)):
                exits=[_shift(q,dy=1),q];break
        if not exits:
            raise RuntimeError("emergency_exit_unverified")
    if len(plugs)> (4 if underground else 3):
        raise RuntimeError("emergency_shaft_open_side")
    cover=_cover_item(stock,len(plugs))
    self_fund=False
    if not cover and not underground:
        # A soil shaft can provide its own 1-3 sealing blocks. This is only
        # a prospective budget: actual pickup is checked again after digging.
        soil_drops=sum(n in _REFUGE_DIRT_DROPS for n in materials)
        if stock["dirt"]+soil_drops>=len(plugs):
            cover="dirt"
            self_fund=True
    if not cover:raise RuntimeError("emergency_cover_unavailable")
    # Put lower side blocks first; the vertical roof is the final seal.
    plugs.sort(key=lambda q:(q==roof,q[1]))
    return {"phase":"sealing","kind":"pocket" if underground else "shaft",
            "pos":list(here),"root":list(root),"surface_y":y,"roof":list(roof),
            "cells":[list(root)],"partial":[],"sealed":False,
            "shaft":shaft,"materials":materials,"tools":tools,
            "plugs":[list(q) for q in plugs],"exit_blocks":[list(q) for q in exits],
            "cover":cover,"self_fund":self_fund,
            "owned_plugs":{},"pending_place":None,"failed_attempts":0}

def _emergency_burrow(ex, mc, here, progress, *, underground=False, player=None):
    """Continue a known shelter or create one after a full material/terrain preflight."""
    from .reachability import cache_for
    from .mining import escape_protected, escape_protection_reason
    progress["emergency"]=True
    cache=cache_for(mc,here)
    marker=_emergency_marker(mc)
    deadline=min(ex.started+20,getattr(mc,"_agent_v4_run_deadline",float("inf")))
    def finish(ok,error=None):
        if marker:
            changed=progress.get("dug",0)+progress.get("sealed_blocks",0)
            if ok or changed:marker["failed_attempts"]=0
            elif error not in ("interrupted_by_danger","emergency_budget"):
                marker["failed_attempts"]=marker.get("failed_attempts",0)+1
                if marker["failed_attempts"]>=2:
                    marker["phase"]="abandon"
                    for q in (here,marker["pos"],marker["root"]):
                        cache.mark_block("night_refuge",q,ttl=60)
            progress.update(refuge_phase=marker.get("phase"),refuge_failures=marker.get("failed_attempts",0))
            _save_emergency_shelter(mc,marker)
        elif error=="emergency_cover_unavailable":
            cache.mark_block("night_refuge_cover",here,ttl=60)
        elif error not in ("interrupted_by_danger","emergency_budget"):
            cache.mark_block("night_refuge",here,ttl=60)
        return ex.end(ok,progress,error)
    def live():
        if time.monotonic()>=deadline-1:raise RuntimeError("emergency_budget")
        st={**(player or {}),**ex.call("/status",method="GET")}
        # Daylight does not override an explicit model decision to construct shelter.
        # Every dig/place remains guarded by terrain and immediate-danger checks.
        # Being injured is a reason to seal a refuge, not to abort its construction.
        if _immediate_environment_danger(st) or st.get("alive") is False or st.get("ready") is False:
            raise RuntimeError("interrupted_by_danger")
        return st
    try:
        st=live()
        if marker is None:
            if cache.block_blocked("night_refuge",here):
                return finish(False,"emergency_site_cached")
            marker=_refuge_plan(ex,mc,here,underground,_refuge_stock(ex))
            marker["dimension"]=st.get("dimension")
            mc._agent_v4_emergency_shelter=marker
        elif marker.get("phase")=="abandon":
            return finish(False,"emergency_site_cached")
        root=_root(marker)
        if marker.get("sealed"):
            space=emergency_space(mc,st,ex)
            if space and space["sealed"]:return finish(True)
        marker["phase"]="sealing"
        if marker.get("shaft") and any(_read(mc,q,ex) not in _NIGHT_AIR for q in marker["shaft"]
                                      if q!=marker["roof"]):
            future={_shift(root,dy=h) for h in (0,1)}
            missing=0
            for q in _boundary(future):
                n=_read(mc,q,ex)
                if q==tuple(marker["roof"]) or n in _NIGHT_AIR and q[1] in (root[1],root[1]+1):
                    missing+=1
                elif not _night_solid(n):
                    return finish(False,"emergency_boundary_unsafe")
            available=_refuge_stock(ex)
            future_dirt=sum(_block(ex,q) in _REFUGE_DIRT_DROPS
                            for q in marker["shaft"]) if marker.get("self_fund") else 0
            if (missing>3 or not _cover_item(available,missing) and not
                    (marker.get("self_fund") and available["dirt"]+future_dirt>=missing)):
                return finish(False,"emergency_cover_unavailable")
        # Reconcile every column cell after a possibly interrupted mutation.
        for q,expected,tool in zip(marker.get("shaft",[]),marker.get("materials",[]),marker.get("tools",[])):
            st=live();pos=_position(st.get("pos"))
            n=_block(ex,q)
            # Already placed roof is not a shaft block to excavate again.
            if q==marker.get("roof") and (str(q) in marker.get("owned_plugs",{}) or
                    marker.get("pending_place")==q and n==marker.get("cover")):continue
            if n in _NIGHT_AIR:continue
            protected=escape_protection_reason(mc,q)
            if (n!=expected or not pos or pos[:1]+pos[2:]!=q[:1]+q[2:] or
                    abs(pos[1]-q[1])>3 or protected not in (None,"underfoot_support")):
                return finish(False,"emergency_dig_unverified")
            if tool:ex.call("/equip",{"item":tool,"slot":"hand"})
            # Keep soil from the shaft when it is needed to close the roof.
            # collect=True is a pickup attempt, never proof of possession.
            collect=bool(marker.get("self_fund") and expected in _REFUGE_DIRT_DROPS)
            ex.call("/dig",{"pos":q,"collect":collect})
            if _block(ex,q) not in _NIGHT_AIR:return finish(False,"emergency_dig_unverified")
            progress["dug"]=progress.get("dug",0)+1
        # An existing expanded refuge may need repair from its current
        # cell rather than returning to a distant original root.
        if not marker.get("shaft") or marker.get("phase")=="sealing":
            space=emergency_space(mc,st,ex)
            at=tuple(_position(st.get("pos")) or ())
            if space and at in space["walk"] and at!=root:
                to=_walk_inside(ex,space,st["pos"],root)
                progress["repair_return"]=True
                return finish(True)
        # Falling takes real game ticks. Do not seal before the server
        # confirms the intended standing cell.
        for _ in range(8):
            st=live()
            if _position(st.get("pos"))==list(root):break
            time.sleep(.15)
        if _position(st.get("pos"))!=list(root):
            return finish(False,"emergency_descent_unverified")
        interior=_night_interior(marker)
        boundary=_boundary(interior)
        missing=[]
        for q in sorted(boundary,key=lambda q:(q==tuple(marker["roof"]),q[1])):
            n=_read(mc,q,ex)
            if _night_solid(n):
                if marker.get("pending_place")==list(q) and n==marker.get("cover"):
                    marker.setdefault("owned_plugs",{})[str(list(q))]=n
                    marker["pending_place"]=None
                continue
            if n not in _NIGHT_AIR or q==_shift(root,dy=-1) or math.dist(root,q)>3 or escape_protected(mc,q):
                return finish(False,"emergency_boundary_unsafe")
            missing.append(list(q))
        if len(missing)>4:return finish(False,"emergency_shaft_open_side")
        cover=_cover_item(_refuge_stock(ex),len(missing)) if missing else marker.get("cover")
        if missing and not cover:
            return finish(False,"emergency_collected_cover_missing" if marker.get("self_fund")
                          else "emergency_cover_unavailable")
        for q in missing:
            st=live()
            if _position(st.get("pos"))!=list(root) or _block(ex,q) not in _NIGHT_AIR:
                return finish(False,"emergency_seal_position_changed")
            if not any(_night_solid(_read(mc,_shift(q,dx,dy,dz),ex))
                       for dx,dy,dz in ((0,-1,0),(1,0,0),(-1,0,0),(0,0,1),(0,0,-1),(0,1,0))):
                return finish(False,"emergency_plug_unsupported")
            marker["cover"]=cover;marker["pending_place"]=q
            ex.call("/place",{"item":cover,"x":q[0],"y":q[1],"z":q[2]})
            if _block(ex,q)!=cover:return finish(False,"emergency_seal_unverified")
            marker.setdefault("owned_plugs",{})[str(q)]=cover
            marker["pending_place"]=None
            if _position(live().get("pos"))!=list(root):
                return finish(False,"emergency_seal_position_changed")
            progress["sealed_blocks"]=progress.get("sealed_blocks",0)+1
            cache.clear_paths()
        st=live()
        space=emergency_space(mc,st,ex)
        if not space or not space["sealed"]:return finish(False,"night_boundary_unverified")
        marker["phase"]="work"
        progress.update(temporary_shelter_pos=marker["pos"],shelter_sealed=True,
                        roof=marker["roof"],roof_item=cover)
        return finish(True)
    except Exception as exc:
        return finish(False,str(getattr(exc,"code",None) or exc))

def emerge_emergency(ex, mc, obs, *, allow_night=False):
    """Unseal a verified exit on explicit V5 intent; preserve V4 dawn default."""
    from .obs_builder import day_phase
    from .shaft_route import shaft_for
    from .skills_world import _MiningWorldClient
    from .mining import ascend_staircase
    from .reachability import cache_for
    from .reflex import hostile_entities, item_counts

    marker = _emergency_marker(mc)
    if not isinstance(marker, dict):
        return None
    player = obs.get("player") or {}
    if ((allow_night or day_phase(player.get("time_of_day")) == "day") and marker.get("sealed") and
            isinstance(player.get("health"), (int, float)) and player["health"] <= 12):
        dangerous = [e for e in hostile_entities(obs, 18) if (
            e["dist"] <= 5 or
            (str(e.get("name", "")).removeprefix("minecraft:") in
             {"skeleton", "stray", "bogged", "pillager", "witch"} and e["dist"] <= 16) or
            (str(e.get("name", "")).removeprefix("minecraft:") == "creeper" and e["dist"] <= 10))]
        if dangerous:
            return ex.end(False, {"shelter_sealed": True,
                                  "detail": "unsafe_emergence_hostiles",
                                  "hostiles_near_exit": [e.get("name") for e in dangerous]},
                          "hazard_detected")
    here = _position(player.get("pos"))
    space=emergency_space(mc,player,ex)
    if not here or space is None:return None
    if not allow_night and day_phase(player.get("time_of_day")) != "day":
        return ex.end(False, {"shelter_sealed": space["sealed"]}, "wait_for_dawn")
    if marker.get("phase") in ("sealing","abandon") and tuple(here)!=space["root"]:
        delattr(mc,"_agent_v4_emergency_shelter")
        return ex.end(True,{"night_activity":"exit","navigation_status":"deferred"})
    if tuple(here)!=space["root"] and not marker.get("exiting"):
        to=_walk_inside(ex,space,player["pos"],space["root"])
        return ex.end(True,{"night_activity":"return","to":to,"navigation_status":"progress"})
    live=ex.call("/status",method="GET")
    if not allow_night and day_phase(live.get("time_of_day",player.get("time_of_day")))!="day":
        return ex.end(False,{"night_activity":"return"},"wait_for_dawn")
    if _position(live.get("pos"))!=here or (not marker.get("exiting") and tuple(here) not in space["walk"]):
        return ex.end(False,{"night_activity":"return"},"night_return_unverified")
    roof = marker["roof"]
    exits=marker.get("exit_blocks",[roof])
    from .skills_resource import _best_tool
    from .mining import escape_protection_reason
    stock=_refuge_stock(ex)
    for q in exits:
        n=_block(ex,q)
        if n in _NIGHT_AIR:continue
        owned=marker.get("owned_plugs")
        # Legacy successful shaft records predate owned_plugs.
        expected=owned.get(str(q)) if owned is not None else n if q==roof else None
        protected=escape_protection_reason(mc,q)
        # Even an owned plug may never replace a verified stair tread.
        if expected!=n or protected is not None:
            return ex.end(False,{"night_activity":"exit"},"emergency_exit_changed")
        tool=_best_tool(stock,n) or (_best_tool(stock,"stone") if n=="cobbled_deepslate" else None)
        if tool:ex.call("/equip",{"item":tool,"slot":"hand"})
        ex.call("/dig",{"pos":q,"collect":False})
        if _block(ex,q) not in _NIGHT_AIR:
            return ex.end(False,{"night_activity":"exit"},"roof_dig_unverified")
    if marker.get("shaft_refuge"):
        from .shaft_route import note_shaft_shelter
        note_shaft_shelter(mc, marker, sealed=False)
    if marker.get("kind")=="pocket":
        delattr(mc,"_agent_v4_emergency_shelter")
        cache_for(mc,here).clear_paths()
        return ex.end(True,{"night_activity":"exit","navigation_status":"progress","surface_reached":False})

    marker["sealed"] = False
    marker["exiting"] = True
    stock = item_counts({"inventory": ex.call("/inventory", method="GET").get("items") or []})
    climb = ascend_staircase(_MiningWorldClient(ex), here, marker["surface_y"], stock,
                             cache_for(mc, here), None, max_steps=4,
                             allow_hand_dig=True, underground=True)
    status = ex.call("/status", method="GET")
    outside = _position(status.get("pos"))
    entry = (shaft_for(mc) or {}).get("entry_pos")
    target_y = max(marker["surface_y"], entry[1]) if isinstance(entry, list) and len(entry) == 3 else marker["surface_y"]
    success = bool(outside and outside[1] >= marker["surface_y"])
    surface_reached = bool(outside and outside[1] >= target_y)
    if success:
        clear_emergency_shelter(mc)
    return ex.end(success, {"roof_open": True, "climb": climb,
                            "burrow_exited": success,
                            "surface_target_y": target_y,
                            "surface_reached": surface_reached},
                  None if success else "emergence_incomplete")

def in_sealed_night_burrow(mc, player, events, *, obs=None):
    """Wait only while a verified emergency refuge is sealed and undisturbed."""
    from .obs_builder import day_phase
    from .reflex import hostile_entities

    marker = _emergency_marker(mc)
    if not isinstance(marker, dict) or not marker.get("sealed"):
        return False
    if day_phase(player.get("time_of_day")) not in ("dusk", "night"):
        health = player.get("health", 20)
        if not isinstance(health, (int, float)) or health > 12 or not obs:
            return False
        if not any(e["dist"] <= 5 or (
                str(e.get("name", "")).removeprefix("minecraft:") in
                {"skeleton", "stray", "bogged", "pillager", "witch"} and e["dist"] <= 16)
                for e in hostile_entities(obs, 18)):
            return False
    if events or any(player.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire")):
        return False
    pos, saved = player.get("pos"), marker.get("pos")
    if (not isinstance(pos, (tuple, list)) or len(pos) != 3 or
            not isinstance(saved, (tuple, list)) or len(saved) != 3):
        return False
    return (abs(pos[0] - (saved[0] + .5)) <= 1.5 and
            abs(pos[2] - (saved[2] + .5)) <= 1.5 and
            pos[1] <= marker.get("surface_y", 64) - 2)

def should_wait_underground_night(mc, obs, events):
    """Soft preference: wait only under a probed natural roof without danger.

    Re-probe terrain every 20 seconds. Any danger, water, fire or daylight
    immediately returns control to normal autonomous decision-making.
    """
    from .obs_builder import day_phase
    from .reflex import hostile_entities

    player = obs.get("player") or {}
    pos = player.get("pos")
    if (day_phase(player.get("time_of_day")) not in ("dusk", "night") or
            not isinstance(pos, (tuple, list)) or len(pos) != 3 or
            player.get("dimension") not in (None, "overworld", "unknown") or
            events or any(player.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire")) or
            hostile_entities(obs, 12)):
        return False
    here = _position(pos)
    if here is None or not hasattr(mc, "base"):
        return False
    home = player.get("home_pos")
    if isinstance(home, (list, tuple)) and len(home) == 3 and math.hypot(
            pos[0] - home[0], pos[2] - home[2]) <= 3.5:
        return False
    marker = getattr(mc, "_agent_v4_night_cover_cache", None)
    now = time.monotonic()
    if not isinstance(marker, dict) or marker.get("pos") != here or marker.get("until", 0) <= now:
        covered = False
        for dy in (2, 4, 7):
            try:
                block = mc.call("/get_block", {"pos": [here[0], here[1] + dy, here[2]]})
                name = (block.get("result") or {}).get("name")
            except Exception:
                break
            if _night_solid(name):
                covered = True
                break
        marker = {"pos": here, "covered": covered, "until": now + 20}
        mc._agent_v4_night_cover_cache = marker
    return bool(marker["covered"])

def setup_shelter(mc, obs, args, *, reflex_cb=None) -> dict:
    """Reuse a nearby main shaft before considering any new shelter work."""
    from .skills_world import _Execution, _SURVIVAL_SKILL_INTERRUPTS, _Interrupted, _error
    from .shelter_hillside import _try_hillside_shelter
    ex = _Execution(mc, "interact_world", reflex_cb, interrupt_kinds=_SURVIVAL_SKILL_INTERRUPTS)
    args = args if isinstance(args, dict) else {}
    deadline = ex.started + 30
    progress = {
        "home_pos": None,
        "home_complete": False,
        "home_secure_now": False,
        "shelter_type": None,
    }
    try:
        st = ex.call("/status", method="GET")
        here = _position(st.get("pos"))
        if (not here or st.get("busy") or st.get("ready") is False or
                _immediate_environment_danger(st)):
            return ex.end(False, progress, "unsafe_location")
        dim = st.get("dimension") or (obs.get("player") or {}).get("dimension")
        space = emergency_space(mc, st, ex)
        if space and space.get("sealed"):
            progress.update(shelter_type="emergency_burrow", shelter_sealed=True,
                            home_secure_now=True)
            return ex.end(True, progress)
        from .shaft_route import (night_refuge_target, nearest_trunk_cell,
                                  verify_shaft_stance)
        refuge = night_refuge_target(mc, here, dimension=dim, max_distance=28)
        if refuge:
            progress.update(shaft_refuge_pos=refuge["pos"],
                            shaft_refuge_distance=refuge["distance"],
                            shaft_needs_extension=refuge["needs_extension"],
                            shelter_type="existing_main_shaft")
            if (not refuge["needs_extension"] and refuge["distance"] <= 1.5 and
                    nearest_trunk_cell(mc, here, radius=.6) is not None and
                    verify_shaft_stance(mc, here, dim, ex)):
                footing = [here[0], here[1]-1, here[2]]
                ceiling = [here[0], here[1]+1, here[2]]
                if (is_supportive(_block(ex, footing)) and
                        _block(ex, here) in _NIGHT_AIR and
                        _block(ex, ceiling) in _NIGHT_AIR):
                    progress.update(night_activity="work", shaft_stance_verified=True,
                                    shelter_sealed=False)
                    return ex.end(True, progress)
            # A remembered shaft may be close geometrically but separated by
            # water or hostile terrain. Explicit local refuge preference is
            # still subject to the three-block preflight and route protection.
            if args.get("prefer_emergency") is True:
                progress["shaft_return_bypassed"] = True
                return _emergency_burrow(
                    ex, mc, here, progress,
                    underground=bool((obs.get("player") or {}).get("underground")),
                    player=st)
            progress.update(detail=("extend_main_shaft" if refuge["needs_extension"]
                                    else "return_main_shaft"),
                            navigation_status="deferred",
                            next_step_hint=(
                                "Return to shaft_refuge_pos and extend the existing mine_down staircase safely; do not excavate an emergency pocket"
                                if refuge["needs_extension"] else
                                "Use explore_move to shaft_refuge_pos, then verify dry footing and headroom; do not excavate an emergency pocket"))
            return ex.end(False, progress, "blocked_or_unreachable")
        stock, _ = _stock(ex)
        direction = args.get("direction") if args.get("direction") in _DIR else None
        seal = args.get("seal") if isinstance(args.get("seal"), bool) else True
        hill = _try_hillside_shelter(ex, mc, here, stock, dim, progress, deadline,
                                     direction=direction, seal=seal)
        if hill is not None:
            progress.update(
                home_pos=hill.get("home_pos"),
                home_complete=bool(hill.get("home_complete")),
                home_secure_now=bool(hill.get("home_secure_now")),
                shelter_type="hillside_dug_in",
            )
            return ex.end(True, progress)
        if args.get("prefer_hillside") and direction is not None:
            return ex.end(False, progress, progress.get("build_phase") or "no_suitable_hillside")
        underground = bool((obs.get("player") or {}).get("underground"))
        return _emergency_burrow(ex, mc, here, progress, underground=underground, player=st)
    except _Interrupted:
        return ex.end(False, progress, "interrupted_by_danger")
    except Exception as exc:
        return ex.end(False, progress, _error(exc))

from .shelter import (
    _BURROW_GROUND,
    _DIR,
    _NIGHT_AIR,
    _NIGHT_DIRS,
    _NIGHT_LIGHT,
    _REFUGE_DIRT_DROPS,
    _block,
    _cover_item,
    _emergency_marker,
    _immediate_environment_danger,
    _position,
    _refuge_stock,
    _save_emergency_shelter,
    _stock,
    clear_emergency_shelter,
)
from .shelter_geometry import (
    _boundary,
    _night_interior,
    _night_solid,
    _read,
    _root,
    _shift,
    emergency_space,
)
