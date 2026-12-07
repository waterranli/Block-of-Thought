"""Bounded terrain evidence, independent of absolute world height."""
import math
from .shaft_route import shaft_for, reset_shaft, closest_segment
from .home_memory import current_home

from .mining import AIR
ROCK = {"stone", "deepslate", "granite", "diorite", "andesite", "tuff",
        "cobblestone", "cobbled_deepslate", "dirt", "gravel", "sand", "sandstone"}
_KEY = "_agent_v4_surface_anchor"
_EVIDENCE = "_agent_v4_terrain_evidence"
_PROBE = "_agent_v4_terrain_probe"
_NATURAL = {"grass_block","grass","short_grass","tall_grass","podzol","mycelium",
            "fern","large_fern","dandelion","poppy","blue_orchid","allium",
            "azure_bluet","oxeye_daisy","cornflower","lily_of_the_valley",
            "sunflower","rose_bush","lilac","peony","sugar_cane","cactus",
            "dead_bush","snow","snow_block"}
_GROUND = {"grass_block","podzol","mycelium","sand","red_sand","snow_block"}
_SURFACE_ANIMALS = {"cow","sheep","pig","chicken","horse","rabbit","donkey","goat"}
_MAX_PROBES = 8
_MAX_AGE = 5


def reset_terrain(mc):
    for key in (_KEY,_EVIDENCE,_PROBE):
        if hasattr(mc,key):
            delattr(mc,key)


def _pos(p):
    return isinstance(p,(list,tuple)) and len(p)==3 and all(
        type(x) in (int,float) and math.isfinite(x) for x in p)


def _natural(name):
    return isinstance(name,str) and (name in _NATURAL or name.endswith(("_log","_leaves")))


def _rock(name):
    return name in ROCK or isinstance(name,str) and name.endswith("_ore")


def _open(name):
    return name in AIR or isinstance(name,str) and name.endswith("_leaves")


def _near_surface(blocks,pos):
    return any(_pos(q) and _natural(name) and
               math.hypot(q[0]-pos[0],q[2]-pos[2]) <= 8 and abs(q[1]-pos[1]) <= 4
               for q,name in blocks.items())


def terrain_state(mc, raw, *, probe=False, step=None, recent_steps=()):
    """Bounded local evidence plus non-renewable, spatially limited continuity."""
    player = raw.get("player") or raw.get("status") or {}
    pos, dimension = player.get("pos"), player.get("dimension")
    unknown = {"state":"unknown","confidence":"low","source":"insufficient_evidence"}
    if not _pos(pos) or dimension not in (None,"unknown","overworld","minecraft:overworld"):
        reset_terrain(mc)
        if dimension not in (None,"unknown","overworld","minecraft:overworld"):
            reset_shaft(mc)
        return unknown
    anchor = getattr(mc,_KEY,None)
    if anchor and (anchor["dimension"] != dimension or
                   math.hypot(pos[0]-anchor["pos"][0],pos[2]-anchor["pos"][2]) > 24):
        if hasattr(mc,_KEY):
            delattr(mc,_KEY)
        anchor = None
    prior = getattr(mc,_EVIDENCE,None)
    if prior and (prior["dimension"] != dimension or
                  math.hypot(pos[0]-prior["pos"][0],pos[2]-prior["pos"][2])>12 or
                  abs(pos[1]-prior["pos"][1])>3):
        delattr(mc,_EVIDENCE)
        prior = None
    route = shaft_for(mc)
    if route and dimension not in (None,"unknown") and route.get("dimension") not in (None,"unknown",dimension):
        reset_shaft(mc)
        route = None
    home = current_home(mc,dimension)
    house = home.get("home_pos") if home and home.get("home_complete") and not home.get("_needs_world_validation") else None
    inside_home = (_pos(house) and abs(pos[1]-house[1]) <= 1.5 and
                   math.hypot(pos[0]-house[0],pos[2]-house[2]) <= 1.5)
    marker = getattr(mc,"_agent_v4_emergency_shelter",None) or {}
    top = marker.get("pos")
    in_burrow = (marker.get("sealed") is True and _pos(top) and math.floor(pos[0]) == math.floor(top[0])
                 and math.floor(pos[2]) == math.floor(top[2]) and
                 top[1]-3 <= pos[1] <= top[1]-2 and marker.get("dimension") in (None,dimension))
    result = dict(unknown)
    wet = any(player.get(k) for k in ("in_water","submerged","in_lava"))
    def known(state,confidence,source):
        return {"state":state,"confidence":confidence,"source":source}
    if inside_home and not wet:
        result = known("surface","high","home")
    elif in_burrow:
        result = known("underground","high","emergency_shelter")
    elif (route and route.get("surface_entry") and route.get("dimension") in (None,dimension)
          and pos[1]>=route["entry_pos"][1]-.3 and math.dist(pos,route["entry_pos"])<=2 and not wet):
        result = known("surface","high","shaft_route")
    elif (route and route.get("surface_entry") and route.get("dimension") in (None,dimension)
          and len(route["waypoints"])>1 and pos[1]<route["entry_pos"][1]-2
          and closest_segment(pos,route["waypoints"])[0]<=2.5):
        result = known("underground","high","shaft_route")
    else:
        visible = {tuple(math.floor(v) for v in b["pos"]): b.get("name")
                   for b in (raw.get("visible_blocks") or [])
                   if isinstance(b,dict) and _pos(b.get("pos"))}
        for name,points in ((raw.get("nearby") or {}).get("blocks") or {}).items():
            for q in points:
                if _pos(q):
                    visible.setdefault(tuple(map(math.floor,q)),name)
        from .voxel_cache import LocalVoxelCache
        _vc = LocalVoxelCache(mc)
        x,y,z = map(math.floor,pos)
        count = 0
        def read(q):
            nonlocal count
            if q not in visible:
                _cached = _vc.get(q)
                if isinstance(_cached, str):
                    visible[q] = _cached
                    return _cached
            if q not in visible and probe and count < _MAX_PROBES:
                count += 1
                try:
                    reply = mc.call("/get_block",{"pos":list(q)})
                    visible[q] = None if reply.get("ok") is False else (reply.get("result") or {}).get("name")
                except Exception:
                    visible[q] = None
            return visible.get(q)
        roof = [read((x,y+dy,z)) for dy in (2,3,4)]
        floor = read((x,y-1,z))
        natural = _near_surface(visible,pos)
        animal = any(isinstance(e,dict) and e.get("name") in _SURFACE_ANIMALS and _pos(e.get("pos"))
                     and math.dist(pos,e["pos"])<=10 and abs(pos[1]-e["pos"][1])<=3
                     for e in (raw.get("nearby_entities") or []))
        covered = sum(_rock(v) for v in roof)>=2
        open_column = all(_open(v) for v in roof)
        ground = floor in _GROUND
        if covered and not natural:
            result = known("underground","medium","local_blocks")
        elif not covered and open_column and (natural or ground) and not wet:
            result = known("surface","medium","local_blocks")
        else:
            # When a short roof is ambiguous, inspect up to two nearby columns.
            # Do not turn an empty underground chamber into a surface anchor.
            previous_probe = getattr(mc,_PROBE,None)
            last = (recent_steps or [{}])[-1]
            changed = (last.get("skill") in ("mine_down","gather_block") and last.get("ok") is True
                       or last.get("skill") == "interact_world" and last.get("ok") is True)
            extend = (not previous_probe or step is None or previous_probe["dimension"] != dimension
                      or math.dist(pos,previous_probe["pos"])>=2 or changed
                      or not isinstance(previous_probe["step"],int)
                      or step-previous_probe["step"]>=3 or step<previous_probe["step"])
            if probe and extend and not wet and not covered and all(v is not None for v in roof):
                setattr(mc,_PROBE,{"pos":list(pos),"step":step,"dimension":dimension})
                if not natural and not ground and not animal:
                    try:
                        reply = mc.call("/find_blocks",{"types":sorted(_NATURAL|{"oak_leaves","jungle_leaves","spruce_leaves","birch_leaves","acacia_leaves","dark_oak_leaves","mangrove_leaves","cherry_leaves"}),"radius":10,"limit":12})
                        for b in (reply.get("result") or {}).get("blocks",[]):
                            if isinstance(b,dict) and _pos(b.get("pos")):
                                visible[tuple(map(math.floor,b["pos"]))] = b.get("name")
                        natural = _near_surface(visible,pos)
                    except Exception:
                        pass
                if natural or ground or (animal and floor in {"dirt","sand","red_sand"}):
                    # Choose two opposite offsets along the axis of nearby evidence.
                    candidates = [(q,name) for q,name in visible.items() if _natural(name)
                                  and abs(q[1]-pos[1])<=4 and math.hypot(q[0]-pos[0],q[2]-pos[2])<=8]
                    dx,dz = (2,0)
                    if candidates:
                        q,_ = min(candidates,key=lambda v:math.dist(v[0],pos))
                        if abs(q[2]-z)>abs(q[0]-x):
                            dx,dz = (0,2)
                    side = [[read((x+sign*dx,y+dy,z+sign*dz)) for dy in (2,4)] for sign in (1,-1)]
                    # Two observed open samples plus independent natural evidence.
                    if any(all(_open(v) for v in col) for col in side):
                        result = known("surface","medium","local_columns")
            if result["state"]=="unknown" and covered and anchor and pos[1]<anchor["pos"][1]-2:
                result = known("underground","medium","local_blocks")
        if result["state"]=="unknown":
            result["evidence"] = {"roof":roof,"floor":floor,"natural":natural,"probes":count}
            # A later ambiguous observation may inherit only from independent
            # evidence, never from the last inherited result.
            age = step-prior["step"] if isinstance(step,int) and prior else None
            last = (recent_steps or [{}])[-1]
            moved_down = last.get("skill")=="mine_down" and (
                last.get("ok") is True or (last.get("progress") or {}).get("steps_completed",0)>0)
            if (prior and age is not None and 0<=age<=_MAX_AGE and not wet and not moved_down
                    and math.hypot(pos[0]-prior["pos"][0],pos[2]-prior["pos"][2])<=12
                    and abs(pos[1]-prior["pos"][1])<=3 and not covered
                    and prior["state"]=="surface"):
                result = known("surface","low","continuity")
                result["evidence_age_steps"] = age
            elif (prior and age is not None and 0<=age<=_MAX_AGE and not wet and not natural
                  and prior["state"]=="underground" and not open_column
                  and math.dist(pos,prior["pos"])<=6):
                result = known("underground","low","continuity")
                result["evidence_age_steps"] = age
            elif wet or moved_down or covered:
                if hasattr(mc,_EVIDENCE):
                    delattr(mc,_EVIDENCE)
    if result["state"]!="unknown" and result["source"]!="continuity":
        if isinstance(step,int):
            setattr(mc,_EVIDENCE,{"state":result["state"],"pos":list(pos),
                                  "dimension":dimension,"step":step})
        if result["state"]=="surface":
            anchor = {"pos":list(pos),"dimension":dimension}
            setattr(mc,_KEY,anchor)
    if anchor:
        result["last_surface_pos"] = anchor["pos"]
    return result


def mobility_state(recent_steps):
    """Use a six-step local window; scans do not erase real failure evidence."""
    failures,latest=0,None
    for row in reversed((recent_steps or [])[-6:]):
        p=row.get("progress") or {}
        point=(row.get("checkpoint") or {}).get("pos")
        if _pos(point):
            if _pos(latest) and math.dist(point,latest)>2:
                break
            if latest is None:
                latest=point
        if (p.get("dug_blocks",0) or p.get("placed_blocks",0) or
                (row.get("skill")=="mine_down" and p.get("steps_completed",0))):
            break
        if row.get("skill")!="explore_move":
            continue
        state=p.get("navigation_status")
        detail=p.get("movement_error") or p.get("detail")
        if state=="deferred" or detail in ("wait_for_dawn","night_long_travel_forbidden"):
            break
        if (state in ("interrupted","unknown") or row.get("error")=="interrupted_by_danger"
                or detail in ("timeout_unknown_outcome",
                              "movement_unverified","busy","not_ready","navigation_budget")):
            continue
        moved=(p.get("moved",0)>.5 or p.get("climbed",0)>=.7 or p.get("steps_completed",0))
        if moved or (row.get("ok") is True and (p.get("reached") or state=="progress")):
            if not failures:
                return {"state":"free","failed_moves":0}
            break
        if row.get("ok") is True:
            continue
        if (state=="blocked" or row.get("error") in ("blocked_or_unreachable","timeout") or
                detail in ("no_progress","partial_no_progress","upward_path_blocked","stalled")):
            failures+=1
    return {"state":"trapped" if failures>=2 else "unknown","failed_moves":failures}


def surface_reached(terrain):
    """Tri-state: unknown evidence must not become confirmed underground or surface."""
    state = terrain.get("state")
    if terrain.get("source") == "continuity":
        return None
    return True if state == "surface" else False if state == "underground" else None


def is_underground(player):
    return (player.get("terrain") or {}).get("state") == "underground" or (
        not player.get("terrain") and player.get("underground") is True)


def is_on_surface(player):
    """Unified surface check: prefer terrain.state; fall back to anchor/Y only when unknown."""
    t = player.get("terrain") or {}
    st = t.get("state")
    if st == "surface":
        return True
    if st == "underground":
        return False
    pos = player.get("pos")
    if not _pos(pos):
        return True
    anchor = t.get("last_surface_pos")
    if _pos(anchor):
        return pos[1] >= anchor[1] - 4.0
    return pos[1] >= 58.0


def ascent_target(mc, pos, steps):
    """A relative bounded segment, capped at a nearby verified entrance."""
    target = math.floor(pos[1]) + max(1,min(6,int(math.ceil(steps))))
    route = shaft_for(mc)
    if route and route.get("surface_entry"):
        entry = route.get("entry_pos")
        if (_pos(entry) and entry[1] > pos[1] and
                math.hypot(pos[0]-entry[0],pos[2]-entry[2]) <= 24):
            target = min(target,entry[1])
    return min(319,target)


def shore_height(pos, ground):
    """Prefer a reachable bank relative to the swimmer, not sea level."""
    return _pos(pos) and _pos(ground) and pos[1]-2 <= ground[1] <= pos[1]+3
