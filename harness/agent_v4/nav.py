"""V5 nav: extracted Layer-2 execution logic."""
from __future__ import annotations

import math
import time

from .block_physics import is_canopy, is_hazard, is_passable, is_supportive
from .resource_eval import DRY_PASSABLE, observed_material
from .reflex import SHORE_FREE, item_counts
from .reachability import cache_for
from .mining import escape_protected, ESCAPE_ROCK, ESCAPE_SOIL, PICKS
from .cave_water import FILLERS
from .voxel_cache import voxels_for
from .world_ops import pos3 as _pos3


# Re-exports in legacy entry modules preserve old import paths.
from .world_runtime import (
    _Interrupted,
    _error,
    _moved,
)

_DIRECTIONS = {"north": (0, -1), "south": (0, 1),
               "east": (1, 0), "west": (-1, 0)}

NAV_SEGMENT = 20

NAV_SEGMENTS = 3

NAV_SECONDS = 20

NAV_ATTEMPTS = 4

_DRY_DESCENT_REOBSERVE = 2  # Short dry moves should not silently descend a shaft.

NAV_BLOCKED = {"path_not_found", "no_path", "target_unreachable", "blocked_or_unreachable",
               "stalled", "timeout", "upward_path_blocked", "cached_path_blocked", "partial_no_progress"}

NAV_UNKNOWN = {"timeout_unknown_outcome", "transport_or_json_error", "busy", "not_ready",
               "not_connected", "interrupted", "action_unverified"}

_NAV_GROUND = {"stone","cobblestone","deepslate","cobbled_deepslate","dirt","grass_block",
               "coarse_dirt","podzol","sand","gravel","sandstone","andesite","diorite",
               "granite","stone_bricks","mud","clay","terracotta","moss_block"}

def _nav_distance(pos, target):
    axes = (0, 2) if target[1] is None else (0, 1, 2)
    return math.sqrt(sum((pos[i]-target[i])**2 for i in axes))

def _nav_center(x):
    return x+.5 if float(x).is_integer() else x

def _nav_remaining(ex):
    return getattr(ex, "nav_seconds", NAV_SECONDS)-(time.monotonic()-ex.started)

def _nav_walk(ex, pos, target, dimension=None, *, seconds=10, arrival_range=1, deadline=None):
    """One verified movement. A failed HTTP action is never blindly replayed."""
    remaining = _nav_remaining(ex) if deadline is None else deadline-time.monotonic()
    if remaining < 1:
        return pos, "navigation_budget", False, {}
    cache=cache_for(ex.mc,pos)
    if cache.path_blocked(pos,target):
        return pos,"cached_path_blocked",True,{}
    request = {"x":target[0], "z":target[2], "range":arrival_range, "allow_partial":arrival_range!=0,
               "timeout":max(1000, int(min(seconds,remaining)*1000))}
    if target[1] is not None:
        request["y"] = target[1]
    out, error, diagnostics = {}, None, {}
    try:
        out = ex.call("/move_to",request)
        if out.get("dimension_changed"):
            return out.get("pos") or pos, "dimension_changed", False, {}
    except _Interrupted:
        raise
    except Exception as exc:
        error = _error(exc)
        diagnostics=getattr(exc,"diagnostics",{}) or {}
    end = out.get("pos")
    try:
        status = ex.call("/status",method="GET")
    except _Interrupted:
        raise
    except Exception:
        # A successful response still proves position at completion, but
        # without current status no additional action should be issued.
        return (end,"status_unavailable",True,{}) if not error and _pos3(end) else (
            pos,error or "movement_unverified",False,{})
    if _pos3(status.get("pos")):
        end=status["pos"]
    if (status.get("busy") or status.get("alive") is False or status.get("ready") is False
            or (dimension not in (None,"unknown") and status.get("dimension") not in
                (None,"unknown",dimension))):
        return end if _pos3(end) else pos,"movement_unverified",False,status
    if error and not _pos3(status.get("pos")):
        return pos,error,False,status
    # Transport-level unknown outcome: require explicit idle/ready observation.
    if error in NAV_UNKNOWN and (status.get("busy","unknown") is not None or
                                 status.get("ready") is not True):
        return end if _pos3(end) else pos,error,False,status
    if not _pos3(end):
        return pos,error or "movement_unverified",False,status
    if not error and out.get("partial") and _nav_distance(end,target)>1.5 and math.dist(pos,end)<.75:
        error="partial_no_progress"
    if status.get("in_water") or status.get("submerged"):
        cache.water_active=True
        error="water_entered"
    elif status.get("in_water") is False and status.get("submerged") is False and not status.get("in_lava"):
        cache.last_dry=list(end)
    if error in NAV_BLOCKED and math.dist(pos,end)<.75 and not status.get("in_water"):
        cache.mark_path(pos,target,error)
    if diagnostics:
        status["movement_diagnostics"]=diagnostics
    return end,error,True,status

def _nav_ground(name):
    return is_supportive(name)

def _dry_segment(ex,pos,target,*,limit=6,deadline=None):
    """A short locally observed walking corridor; no distant terrain oracle."""
    x,y,z=map(math.floor,pos)
    gx,gz=math.floor(target[0]),math.floor(target[2])
    cells=[]
    for _ in range(limit):
        if (x,z)==(gx,gz):break
        if (deadline-time.monotonic() if deadline is not None else _nav_remaining(ex))<1.5:break
        dx,dz=gx-x,gz-z
        # Cardinal cells avoid cutting diagonally through an unverified corner.
        axes=([(1 if dx>0 else -1,0),(0,1 if dz>0 else -1)] if abs(dx)>=abs(dz)
              else [(0,1 if dz>0 else -1),(1 if dx>0 else -1,0)])
        next_cell=None
        for sx,sz in axes:
            if sx and not dx or sz and not dz:continue
            nx,nz=x+sx,z+sz
            names={}
            def read(h):
                if h not in names:
                    b=ex.call("/get_block",{"pos":[nx,h,nz]})
                    names[h]=observed_material(b)
                return names[h]
            # First test the actual neighboring column at walking level.
            # A wet/unknown column is not a candidate for jumping over.
            if read(y) is None or read(y) in _WATER_PASSABLE-DRY_PASSABLE or "lava" in read(y):
                continue
            for h in (y,y+1,y-1):
                if (_nav_ground(read(h-1)) and read(h) in DRY_PASSABLE and read(h+1) in DRY_PASSABLE):
                    next_cell=(nx,h,nz);break
            if next_cell:break
        if next_cell is None:break
        if next_cell[1] < math.floor(pos[1]) - _DRY_DESCENT_REOBSERVE:break
        if cells and (next_cell[0]-x,next_cell[2]-z)!=(first_dx,first_dz):break
        first_dx,first_dz=next_cell[0]-x,next_cell[2]-z
        x,y,z=next_cell;cells.append([x+.5,y,z+.5])
    return cells

def _nav_candidates(ex, pos, target):
    """Observe at most four local cells; no extrapolated terrain or world map."""
    dx,dz=target[0]-pos[0],target[2]-pos[2]
    angle=math.atan2(dz,dx)
    y=math.floor(pos[1])
    for turn in (math.pi/4,-math.pi/4,math.pi/2,-math.pi/2):
        if _nav_remaining(ex)<1:
            break
        x=math.floor(pos[0]+4*math.cos(angle+turn))
        z=math.floor(pos[2]+4*math.sin(angle+turn))
        try:
            names=[ex.call("/get_block",{"pos":[x,y+h,z]}).get("name") for h in (-1,0,1)]
        except _Interrupted:
            raise
        except Exception:
            continue
        if _nav_ground(names[0]) and all(n in SHORE_FREE for n in names[1:]):
            yield [x+.5,y,z+.5]

def _local_open(ex, obs, pos, target):
    """Clear at most one adjacent two-block passage or repair one support."""
    player=obs.get("player") or {}
    if player.get("in_water") or player.get("submerged") or player.get("in_lava"):
        return None
    stock=item_counts(obs)
    pick=next((n for n,_ in PICKS if stock.get(n,0)>0),None)
    filler=next((n for n in FILLERS if stock.get(n,0)>0),None)
    x,y,z=map(math.floor,pos)
    headings=sorted(_DIRECTIONS.values(),key=lambda d:
                    -((target[0]-pos[0])*d[0]+(target[2]-pos[2])*d[1]))
    for dx,dz in headings:
        if _nav_remaining(ex)<4:
            break
        nx,nz=x+dx,z+dz
        cells=[(nx,y+h,nz) for h in (-2,-1,0,1,2)]
        try:
            names=[ex.call("/get_block",{"pos":list(q)}).get("name") for q in cells]
        except _Interrupted:
            raise
        except Exception:
            continue
        if not all(names) or any("water" in n or "lava" in n or n in ("sand","gravel","red_sand") for n in names):
            continue
        build=names[1] in SHORE_FREE
        if build and (not filler or not _nav_ground(names[0]) or escape_protected(ex.mc,cells[1])):
            continue
        if not build and not _nav_ground(names[1]):
            continue
        digs=[(q,n) for q,n in zip(cells[2:4],names[2:4]) if n not in SHORE_FREE]
        if any((n not in ESCAPE_ROCK|ESCAPE_SOIL and not is_canopy(n)) or escape_protected(ex.mc,q)
               or (n in ESCAPE_ROCK and not pick) for q,n in digs):
            continue
        if not digs and not build:
            continue
        # Once any mutation starts, return/reobserve rather than trying another
        # direction on an uncertain outcome.
        if pick and any(n in ESCAPE_ROCK for _,n in digs):
            ex.call("/equip",{"item":pick,"slot":"hand"})
        for q,n in digs:
            if _nav_remaining(ex)<2:
                return None
            ex.call("/dig",{"pos":list(q),"collect":True})
            if ex.call("/get_block",{"pos":list(q)}).get("name") not in SHORE_FREE:
                return None
            cache_for(ex.mc).clear_paths()
        if build:
            if _nav_remaining(ex)<2:
                return None
            ex.call("/place",{"item":filler,"pos":list(cells[1])})
            if ex.call("/get_block",{"pos":list(cells[1])}).get("name")!=filler:
                return None
            cache_for(ex.mc).clear_paths()
        return [nx+.5,y,nz+.5],len(digs),int(build)
    return None

def _is_elevated_wood(name):
    return bool(name and (is_canopy(name) or str(name).endswith(("_log", "_stem", "_wood", "_planks"))))


def _descend_canopy(ex, obs, pos):
    """Dig through underfoot canopy leaves or elevated tree-trunk/plank ledges to descend."""
    player = obs.get("player") or {}
    if player.get("in_water") or player.get("submerged") or player.get("in_lava"):
        return None
    if _nav_remaining(ex) < 4:
        return None
    cur = list(pos)
    dug = 0
    last_st = {}
    for _ in range(4):
        fx, fy, fz = map(math.floor, cur)
        under = observed_material(ex.call("/get_block", {"pos": [fx, fy - 1, fz]}))
        if not _is_elevated_wood(under):
            break
        safe_landing = False
        for depth in range(2, 13):
            probe = observed_material(ex.call("/get_block", {"pos": [fx, fy - depth, fz]}))
            if probe is None or is_hazard(probe) or "water" in probe or "lava" in probe:
                break
            if is_supportive(probe):
                safe_landing = True
                break
        if not safe_landing:
            break
        want_collect = bool(under and str(under).endswith(("_log", "_stem")))
        ex.call("/dig", {"pos": [fx, fy - 1, fz], "collect": want_collect})
        after = observed_material(ex.call("/get_block", {"pos": [fx, fy - 1, fz]}))
        if after not in SHORE_FREE:
            break
        dug += 1
        cache_for(ex.mc).clear_paths()
        st = ex.call("/status", method="GET")
        if _pos3(st.get("pos")):
            cur = list(st["pos"])
            last_st = st
        if cur[1] >= fy - 0.5:
            # Allow gravity a brief tick if server hasn't dropped the player yet.
            time.sleep(0.15)
            st = ex.call("/status", method="GET")
            if _pos3(st.get("pos")):
                cur = list(st["pos"])
                last_st = st
        if cur[1] >= fy - 0.5:
            break
    if not dug:
        return None
    return cur, None, True, last_st, dug, 0


def _dry_open_once(ex, obs, pos, target, dimension):
    """One observable local obstacle edit, never a replacement for server A*."""
    if _nav_remaining(ex) < 6:
        return None
    st = ex.call("/status", method="GET")
    if (st.get("busy") or st.get("ready") is False or st.get("in_water") or
            st.get("submerged") or st.get("in_lava") or not _pos3(st.get("pos")) or
            math.dist(st["pos"], pos) > 1.0):
        return None
    opening = _local_open(ex, obs, st["pos"], target)
    if opening is None:
        return None
    waypoint, dug, placed = opening
    end, error, verified, status = _nav_walk(ex, st["pos"], waypoint, dimension,
                                              seconds=5, arrival_range=0)
    return end, error, verified, status, dug, placed

def _vertical_escape(ex, obs, pos, max_steps=1):
    """Bounded verified vertical pillar steps using documented persistent jump."""
    stock=dict(item_counts(obs))
    pick=next((n for n,_ in PICKS if stock.get(n,0)>0),None)
    cur_pos=pos
    y_start=None
    total_steps=0
    total_dug=0
    total_placed=0
    last_final=None
    dug_positions=[]
    placement_error=None
    for _ in range(max(1,min(3,int(max_steps)))):
        if _nav_remaining(ex)<4:
            break
        status=ex.call("/status",method="GET")
        if (not _pos3(status.get("pos")) or status.get("ready") is False or status.get("busy")
                or status.get("in_water") or status.get("submerged") or status.get("in_lava")
                or status.get("jumping") or status.get("sneaking") or status.get("blocking")):
            break
        x,y,z=map(math.floor,status["pos"])
        if math.dist(status["pos"],cur_pos)>1.5 or escape_protected(ex.mc,(x,y,z)):
            break
        filler=next((n for n in FILLERS if stock.get(n,0)>0),None)
        if not filler:
            break
        cells=[(x,y+h,z) for h in (-1,0,1,2,3,4)]
        names=[ex.call("/get_block",{"pos":list(q)}).get("name") for q in cells]
        if (not _nav_ground(names[0]) or names[1] not in SHORE_FREE or names[2] not in SHORE_FREE
                or any(not n or n in ("sand","gravel","red_sand") or
                       "water" in n or "lava" in n for n in names)):
            break
        digs=[(q,n) for q,n in zip(cells[3:5],names[3:5]) if n not in SHORE_FREE]
        if any(n not in ESCAPE_ROCK|ESCAPE_SOIL or escape_protected(ex.mc,q) or
               (n in ESCAPE_ROCK and not pick) for q,n in digs):
            break
        if pick and any(n in ESCAPE_ROCK for _,n in digs):
            ex.call("/equip",{"item":pick,"slot":"hand"})
        dig_ok=True
        for q,n in digs:
            if _nav_remaining(ex)<3:
                dig_ok=False
                break
            ex.call("/dig",{"pos":list(q),"collect":True})
            if ex.call("/get_block",{"pos":list(q)}).get("name") not in SHORE_FREE:
                dig_ok=False
                break
            total_dug+=1
            dug_positions.append(list(q))
            cache_for(ex.mc).clear_paths()
        if not dig_ok or _nav_remaining(ex)<2:
            break
        # v1.3.11 documents persistent jump plus place. No async control or
        # non-public placement option is required. Restore posture on exit.
        placed_step=False
        ex.call("/posture",{"jump":True})
        try:
            for _ in range(5):
                now=ex.call("/status",method="GET")
                q=now.get("pos")
                if now.get("in_water") or now.get("busy") or not _pos3(q):
                    break
                if q[1]>=y+1 and math.floor(q[0])==x and math.floor(q[2])==z:
                    try:
                        ex.call("/place",{"item":filler,"pos":[x,y,z]})
                    except Exception as exc:
                        # A failed jump-placement can follow *successful*
                        # roof cuts. Keep verified changes for the LLM, and
                        # never retry a write with an unknown server outcome.
                        placement_error=_error(exc)
                        break
                    final=ex.call("/status",method="GET").get("pos")
                    if (ex.call("/get_block",{"pos":[x,y,z]}).get("name")==filler and
                            _pos3(final) and final[1]>=y+.9 and math.floor(final[0])==x and math.floor(final[2])==z):
                        cache_for(ex.mc).clear_paths()
                        stock[filler]-=1
                        if y_start is None:
                            y_start=y
                        total_steps+=1
                        total_placed+=1
                        last_final=final
                        cur_pos=final
                        placed_step=True
                    break
                if _nav_remaining(ex)<1:
                    break
                time.sleep(.08)
        finally:
            ex.call("/posture",{})
        if not placed_step:
            break
    if total_steps>0 and last_final is not None and y_start is not None:
        return {"ok":True,"y_from":y_start,"y_to":math.floor(last_final[1]),"steps_completed":total_steps,
                "climbed":last_final[1]-y_start,"to":last_final,"dug_blocks":total_dug,
                "dug_positions":dug_positions,"placed_blocks":total_placed,
                "placement_error":placement_error,"vertical":True,
                "surface_reached":None,"escaped":None}
    if dug_positions or placement_error:
        return {"ok":False,"steps_completed":0,"dug_blocks":total_dug,
                "dug_positions":dug_positions,"placed_blocks":0,
                "placement_error":placement_error,"error":placement_error or "upward_path_blocked"}
    return None

def _navigate(ex, obs, target):
    player=obs.get("player") or {}
    start=player.get("pos")
    if not _pos3(start):
        return ex.end(False,error="unknown_position")
    pos=start
    dim=player.get("dimension")
    cache=cache_for(ex.mc,start)
    # Local evidence of a recently observed surface stays relevant when a
    # short pit/roof makes the categorical terrain label say underground.
    # A Y-less directional goal must not dive down a known nearby shaft;
    # distant underground routes still belong to the official pathfinder.
    terrain=player.get("terrain") or {}
    last_surface=terrain.get("last_surface_pos")
    dry_land=(terrain.get("state")=="surface" or
              (target[1] is None and
               _pos3(last_surface) and math.dist(start,last_surface)<=6))
    if dry_land and not player.get("in_water") and not player.get("submerged"):
        cache.last_dry=list(start)
    before=_nav_distance(start,target)
    attempts=segments=detours=dug=placed=0
    canopy_descended=False
    error=None
    last_status={}
    verified=True
    # Horizontal GoalNear tolerance must not count an entire un-climbed block
    # as arriving at a caller's explicit height.
    # GoalNear(1.5) is appropriate for a 20m destination but completely
    # swallows a requested one-block move. Scale tolerance to the original
    # intent; an already-at-target coordinate still succeeds honestly.
    arrival_tolerance=min(1.5,max(.25,before*.5))
    reached=lambda p: _nav_distance(p,target)<=arrival_tolerance and (
        target[1] is None or abs(p[1]-target[1])<=.6)
    while not reached(pos) and segments<NAV_SEGMENTS and attempts<NAV_ATTEMPTS and _nav_remaining(ex)>=1:
        horizontal=math.hypot(target[0]-pos[0],target[2]-pos[2])
        ratio=min(1,NAV_SEGMENT/max(horizontal,0.001))
        local=target if ratio==1 else [pos[0]+(target[0]-pos[0])*ratio,None,
                                       pos[2]+(target[2]-pos[2])*ratio]
        old=pos
        if dry_land and (local[1] is None or abs(local[1]-pos[1])<=2):
            corridor=_dry_segment(ex,pos,local)
            if not corridor:
                # Evaluate neighboring dry directions rather than request
                # a far destination across an unobserved water body.
                for candidate in _nav_candidates(ex,pos,local):
                    corridor=_dry_segment(ex,pos,candidate,limit=3)
                    if corridor:
                        detours+=1;break
                if not corridor:
                    error="dry_route_blocked"
                    cache.mark_path(pos,local,error)
                    opened=_dry_open_once(ex,obs,pos,local,dim)
                    if opened is None:
                        opened=_descend_canopy(ex,obs,pos)
                        if opened is not None:
                            canopy_descended=True
                    if opened is not None:
                        pos,error,verified,last_status,d,p=opened
                        dug+=d;placed+=p;segments+=1;attempts+=1
                    break
            # Short, exact endpoint near uncertain terrain. The server may
            # still choose another route; actual status is checked below.
            local=corridor[-1]
            pos,error,verified,last_status=_nav_walk(ex,pos,local,dim,seconds=5,arrival_range=0)
        else:
            # A 1-block GoalNear range can report success while the player is
            # still a whole block below an explicitly requested Y coordinate.
            exact_y=local[1] is not None and abs(local[1]-pos[1])>.6
            exact_short=before<3
            pos,error,verified,last_status=_nav_walk(
                ex,pos,local,dim,arrival_range=0 if exact_y or exact_short else 1)
        attempts+=int(error not in ("cached_path_blocked","navigation_budget"))
        segments+=1
        if not verified or error in NAV_UNKNOWN or error=="dimension_changed" or any(last_status.get(k) for k in ("in_water","submerged","in_lava")):
            break
        if dry_land and verified and last_status.get("in_water") is False and last_status.get("submerged") is False:
            cache.last_dry=list(pos)
        # Regardless of the terrain label, report an unrequested cumulative
        # descent before claiming an X/Z-only destination was reached.
        if target[1] is None and start[1]-pos[1]>=_DRY_DESCENT_REOBSERVE:
            error="vertical_descent_reobserve"
            break
        gain=_nav_distance(old,target)-_nav_distance(pos,target)
        if reached(pos) or gain>=.75:
            if error or reached(pos):
                break # Fresh policy observation before further actions after an error.
            continue
        if error and error not in NAV_BLOCKED:
            break
        if dry_land:
            # Keep the dry safety boundary; a bounded, verified adjacent
            # opening may work where server A* cannot dig or scaffold.
            if error in NAV_BLOCKED or gain < .75:
                opened=_dry_open_once(ex,obs,pos,local,dim)
                if opened is not None:
                    pos,error,verified,last_status,d,p=opened
                    dug+=d;placed+=p;segments+=1;attempts+=1
            break
        # No-progress partial responses and verified path failures share recovery.
        detour_made=False
        for candidate in _nav_candidates(ex,pos,target):
            if attempts>=NAV_ATTEMPTS or _nav_remaining(ex)<1:
                break
            old=pos
            pos,error,verified,last_status=_nav_walk(ex,pos,candidate,dim,seconds=5)
            attempts+=int(error not in ("cached_path_blocked","navigation_budget"))
            if not verified or error in NAV_UNKNOWN or error=="dimension_changed" or any(last_status.get(k) for k in ("in_water","submerged","in_lava")):
                break
            if math.dist(old,pos)>=1 and not error:
                detours+=1
                detour_made=True
                break
            if math.dist(old,pos)>=.75:
                break # Candidate generator was relative to old position.
        if not verified or error in NAV_UNKNOWN or any(last_status.get(k) for k in ("in_water","submerged","in_lava")):
            break
        if not detour_made:
            if (attempts<NAV_ATTEMPTS and _nav_remaining(ex)>=4 and
                    (error in NAV_BLOCKED or player.get("mobility",{}).get("state")=="trapped")):
                try:
                    fresh=ex.call("/status",method="GET")
                    if (fresh.get("in_water") or fresh.get("submerged") or fresh.get("in_lava") or
                            fresh.get("busy") or fresh.get("ready") is False or
                            not _pos3(fresh.get("pos"))):
                        break
                    pos=fresh["pos"]
                    recovery=_local_open(ex,obs,pos,target)
                    if recovery:
                        candidate,dug,placed=recovery
                        pos,error,verified,last_status=_nav_walk(ex,pos,candidate,dim,seconds=5)
                        attempts+=int(error not in ("cached_path_blocked","navigation_budget"))
                except _Interrupted:
                    raise
                except Exception as exc:
                    error=_error(exc)
                    verified=False
            break
        if error:
            break
    after=_nav_distance(pos,target)
    gain=before-after
    wet=any(last_status.get(k) for k in ("in_water","submerged","in_lava"))
    if wet:
        cache.water_active=bool(last_status.get("in_water") or last_status.get("submerged"))
        error="water_entered" if cache.water_active else "lava_entered"
    arrived=verified and not wet and reached(pos) and error not in ("dimension_changed","vertical_descent_reobserve")
    required_gain = .75 if before < 4 else 2.0
    progressed=(verified and not wet and error!="dimension_changed" and
                (gain >= required_gain or
                 (dug+placed>0 and gain>0 and math.dist(start,pos)>=1.5) or
                 (canopy_descended and start[1]-pos[1]>=1.0)))
    status="reached" if arrived else "progress" if progressed else (
        "unknown" if not verified or error in NAV_UNKNOWN or error in ("movement_unverified","dimension_changed") else "blocked")
    if wet:status="water_entered" if cache.water_active else "blocked"
    detail={"navigation_status":status,"from":start,"to":pos,"moved":_moved(start,pos),
            "target":target,"distance_before":round(before,2),"distance_after":round(after,2),
            "distance_reduced":round(gain,2),"remaining_distance":round(after,2),
            "reached":arrived,"partial":not arrived,"segments":segments,
            "detours":detours,"attempts":attempts,"dug_blocks":dug,"placed_blocks":placed}
    if error:
        detail["movement_error"]=error
        if dry_land and status=="blocked":
            # Expose only previously observed block facts, without added RTT.
            dx,dz=target[0]-pos[0],target[2]-pos[2]
            if abs(dx)+abs(dz)>0:
                bx,bz=math.floor(pos[0]),math.floor(pos[2])
                bx+=int(abs(dx)>=abs(dz))*(1 if dx>0 else -1)
                bz+=int(abs(dz)>abs(dx))*(1 if dz>0 else -1)
                for h in (0,1):
                    q=(bx,math.floor(pos[1])+h,bz)
                    name=voxels_for(ex.mc).get(q)
                    if name is not None and not is_passable(name):
                        detail.update(blocker_pos=list(q),blocker_block=name)
                        break
    if last_status.get("movement_diagnostics"):
        detail["movement_diagnostics"]=last_status["movement_diagnostics"]
    return ex.end(arrived or progressed,detail,None if arrived or progressed else error or "partial_no_progress")

_WATER_PASSABLE = SHORE_FREE | {"water","bubble_column","kelp","kelp_plant",
                               "seagrass","tall_seagrass"}
