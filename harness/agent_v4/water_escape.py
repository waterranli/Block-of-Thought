"""V5 water escape: extracted Layer-2 execution logic."""
from __future__ import annotations

import math
import time

from .reflex import stable_water_stand, _trusted_oxygen, SHORE_FREE, item_counts
from .reachability import cache_for
from .mining import escape_protected, ESCAPE_ROCK, ESCAPE_SOIL, PICKS
from .cave_water import FILLERS
from .world_ops import pos3 as _pos3


# Re-exports in legacy entry modules preserve old import paths.
from .world_runtime import (
    _Interrupted,
    _MiningWorldClient,
    _error,
)
from .nav import (
    NAV_SECONDS,
    _DIRECTIONS,
    _WATER_PASSABLE,
    _nav_ground,
    _nav_remaining,
    _vertical_escape,
)

_WATER_FALLING = {"sand","red_sand","gravel"}

_WATER_PROBES = 72

_WATER_TRIALS = 3

_WATER_DIGS = 4

_WATER_PLACES = 6

def _swim_ashore(ex, obs, pos):
    """Plan dry stands, cut banks and construct verified steps in one loop.

    A temporary platform is progress, not completion. Replan from actual
    position each call, and retain the original navigation goal.
    """
    cache=cache_for(ex.mc,pos)
    cache.water_active=True
    progress={"from":pos,"to":pos,"still_in_water":True,"water_recovery":True,
              "escaped_water":False,"dug_blocks":0,"placed_blocks":0,
              "navigation_status":"blocked","recovery_attempts":0}
    reads={}
    probes=0
    trials=0
    stock=item_counts(obs)
    filler=next((n for n in FILLERS if stock.get(n,0)>0),None)
    pick=next((n for n,_ in PICKS if stock.get(n,0)>0),None)

    def read(q, refresh=False):
        nonlocal probes
        q=tuple(q)
        if refresh or q not in reads:
            if probes>=_WATER_PROBES or _nav_remaining(ex)<1:
                return None
            probes+=1
            progress["block_probes"]=probes
            try:
                reads[q]=ex.call("/get_block",{"pos":list(q)}).get("name")
            except _Interrupted:
                raise
            except Exception:
                reads[q]=None
        return reads[q]

    def observe():
        st=ex.call("/status",method="GET")
        if not _pos3(st.get("pos")) or st.get("ready") is False or st.get("alive") is False or st.get("busy") or st.get("in_lava"):
            raise RuntimeError("movement_unverified")
        progress["to"]=st["pos"]
        progress["still_in_water"]=st.get("in_water") is not False or st.get("submerged") is not False
        return st

    def finish(st, plan=None):
        support=stable_water_stand(_MiningWorldClient(ex),st)
        if any(e.get("ok") is True and (e.get("kind") or e.get("type") or e.get("event")) in ex.interrupt_kinds
               for e in ex.alerts if isinstance(e, dict)):
            raise _Interrupted()
        ex.check_safety()
        if support is not None:
            if support not in cache.water_supports:
                cache.water_active=False
                cache.water_supports.clear()
                progress.update(still_in_water=False,water_recovery=False,
                                escaped_water=True,navigation_status="progress",reached=False)
                return ex.end(True,progress)
            progress.update(still_in_water=False,temporary_support=True,reached=False)
            if plan and (progress["placed_blocks"] or
                         math.dist(st["pos"],pos)>=.6):
                progress["navigation_status"]="progress"
                return ex.end(True,progress)
            return None
        if plan:
            end=st["pos"]
            if end[1]-pos[1]>=.9 and math.hypot(end[0]-pos[0],end[2]-pos[2])<=1.6:
                progress["climbed"]=round(end[1]-pos[1],2)
        return None

    def breathable(st):
        oxygen=_trusted_oxygen(st)
        return (st.get("submerged") is False and not st.get("in_lava") and
                (oxygen is None or oxygen>10) and
                not (isinstance(st.get("health"),(int,float)) and st["health"]<=6))

    def near(q,st):
        p=st["pos"]
        return math.dist((p[0],p[1]+1.62,p[2]),tuple(v+.5 for v in q))<=4.5

    def solid(name):
        return _nav_ground(name) or name in ("red_sand","bedrock")

    def candidates(st):
        p=st["pos"]
        x,y,z=map(math.floor,p)
        plans=[]
        # Prefer neighboring cells over remote banks. Scan each column once.
        offsets=[(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1),(1,-1)]
        for dx,dz in offsets:
            if _nav_remaining(ex)<4 or probes>=48:
                break
            nx,nz=x+dx,z+dz
            diagonal=bool(dx and dz)
            # Conservative diagonal motion: both cardinal side cells must
            # be clear of walls, lava and unknowns at the swimmer's height.
            if diagonal and not all(read(q) in _WATER_PASSABLE for q in
                     ((x+dx,y,z),(x+dx,y+1,z),(x,y,z+dz),(x,y+1,z+dz))):
                continue
            for h in (y,y-1,y+1,y-2,y+2):
                if probes>=52:
                    break
                q=(nx,h,nz)
                if h+1-p[1]>1.35 or h+1-p[1]<-2:
                    continue
                names=[read((nx,h+i,nz)) for i in (0,1,2)]
                if not all(names) or any("lava" in n for n in names):
                    continue
                foot,head=names[1:]
                target=(nx+.5,h+1,nz+.5)
                if solid(names[0]) and foot in SHORE_FREE and head in SHORE_FREE:
                    if not cache.block_blocked("water_walk",q):
                        if q not in cache.water_supports or h+1>=p[1]-.1:
                            plans.append((abs(h+1-p[1])+.4*diagonal+
                                          4*(q in cache.water_supports),"walk",q,target,()))
                    continue
                if diagonal or not breathable(st) or escape_protected(ex.mc,q):
                    continue
                # Cut the bank to form a one-step stand. Falling blocks are
                # removed top-down only with verified clear space above.
                edits=tuple((nx,h+i,nz) for i in (2,1) if names[i] not in SHORE_FREE)
                edit_names=[read(e) for e in edits]
                if (solid(names[0]) and edits and len(edits)<=_WATER_DIGS and
                    all(n in ESCAPE_SOIL|ESCAPE_ROCK|_WATER_FALLING for n in edit_names) and
                    all(n not in ESCAPE_ROCK or pick for n in edit_names) and
                    read((nx,h+3,nz)) in SHORE_FREE and
                    all(near(e,st) and e not in cache.water_supports and
                        not escape_protected(ex.mc,e) for e in edits) and
                    not cache.block_blocked("water_cut",q) and
                    not cache.block_blocked("water_cut_column",(nx,0,nz))):
                    falling=any(n in _WATER_FALLING for n in edit_names)
                    plans.append((3+len(edits)+3*falling,"cut",q,target,edits))
                # Make one supported step next to the bank. No placement in
                # occupied cells, no speculative bridging across unknown water.
                if (filler and names[0] in _WATER_PASSABLE and foot in SHORE_FREE and
                    head in SHORE_FREE and near(q,st) and
                    not cache.block_blocked("water_build",q)):
                    supports=((nx,h-1,nz),(nx+dx,h,nz+dz),
                              (nx-dz,h,nz+dx),(nx+dz,h,nz-dx))
                    if any(solid(read(t)) for t in supports):
                        plans.append((3.2+abs(h+1-p[1]),"build",q,target,(q,)))
        # A floating player can place a verified support underneath their
        # current occupied cells, without timed asynchronous controls.
        if filler and breathable(st):
            q=(x,y-1,z)
            if (not escape_protected(ex.mc,q) and read(q) in _WATER_PASSABLE and
                read((x,y,z)) in _WATER_PASSABLE and read((x,y+1,z)) in SHORE_FREE and
                solid(read((x,y-2,z))) and near(q,st) and
                not cache.block_blocked("water_build",q)):
                plans.append((5.5,"build",q,(x+.5,y,z+.5),(q,)))
        return sorted(plans,key=lambda a:a[0])

    def swim(st, target):
        p=st["pos"]
        dx,dz=target[0]-p[0],target[2]-p[2]
        if math.hypot(dx,dz)<.15:
            return observe()
        ex.call("/control",{"forward":True,"jump":True,
                            "yaw":math.atan2(-dx,-dz),"ms":500})
        return observe()

    def seek_shore():
        nonlocal st
        if (trials>=_WATER_TRIALS or _nav_remaining(ex)<3 or
                st.get("in_water") is not True or progress["dug_blocks"] or progress["placed_blocks"]):
            return None
        p=st["pos"]
        try:
            blocks=ex.call("/find_blocks",{"types":["grass_block","sand","dirt","stone"],
                                          "radius":24,"limit":96}).get("blocks") or []
        except _Interrupted:
            raise
        except Exception:
            blocks=[]
        banks=[(b["pos"][0]+.5,b["pos"][1]+1,b["pos"][2]+.5)
               for b in blocks if isinstance(b,dict) and _pos3(b.get("pos"))
               and p[1]-2<=b["pos"][1]<=p[1]+3]
        banks.sort(key=lambda b:math.dist(p,b))
        prior=[v for v in (cache.shore_target,cache.last_dry) if _pos3(v) and math.dist(p,v)<=18]
        progress["shore_candidates"]=len(banks)
        def dry_bank(b):
            bx,by,bz=map(math.floor,b)
            return (_nav_ground(read((bx,by-1,bz))) and
                    all(read((bx,by+h,bz)) in SHORE_FREE for h in (0,1)))
        bank=next((b for b in prior+banks[:8] if dry_bank(b)),None)
        cache.shore_target=bank
        if bank is None:
            return None
        progress["shore_target"]=bank
        swim_deadline=min(ex.started+max(12,NAV_SECONDS-1.5),time.monotonic()+8)
        for _ in range(8):
            if time.monotonic()>=swim_deadline or not breathable(st):break
            p=st["pos"];x,y,z=map(math.floor,p)
            cur_dist=math.hypot(bank[0]-p[0],bank[2]-p[2])
            ordered=[]
            for dx,dz in _DIRECTIONS.values():
                q=(x+dx,y,z+dz)
                target=(q[0]+.5,y,q[2]+.5)
                dist=math.hypot(bank[0]-target[0],bank[2]-target[2])
                if dist<cur_dist and not cache.block_blocked("water_swim",q):
                    ordered.append((dist,q,target))
            ordered.sort()
            chosen=None
            for dist,q,target in ordered:
                if all(read((q[0],q[1]+i,q[2])) in _WATER_PASSABLE for i in (0,1)):
                    chosen=(dist,q,target)
                    break
            if chosen is None:break
            distance,q,target=chosen
            progress["recovery_strategy"]="swim"
            progress["recovery_attempts"]+=1
            before=st["pos"];st=swim(st,target)
            done=finish(st,"swim")
            if done:
                if progress.get("escaped_water"):cache.shore_target=None
                return done
            if math.hypot(st["pos"][0]-before[0],st["pos"][2]-before[2])<.3:
                cache.mark_block("water_swim",q,45);break
            if math.hypot(st["pos"][0]-bank[0],st["pos"][2]-bank[2])<=1.5:break
        if math.hypot(st["pos"][0]-pos[0],st["pos"][2]-pos[2])>=1.0:
            progress.update(navigation_status="progress",reached=False)
            return ex.end(True,progress)
        return None

    try:
        st=observe()
        done=finish(st)
        if done:
            return done
        progress.pop("temporary_support",None)
        progress["navigation_status"]="blocked"
        # A stable dry temporary support is a useful starting point for the
        # next step, not a reason to keep jumping in place.
        if st.get("in_water") is True and st.get("jumping") is not True:
            ex.call("/posture",{"jump":True})
            st=observe()
        if not breathable(st):
            return ex.end(False,{**progress,"navigation_status":"deferred",
                                 "detail":"water_air_priority"},"hazard_detected")
        # Empty-handed swimmers cannot safely build steps and usually cannot
        # cut a rock bank. Search for a verified reachable shore *before*
        # spending the entire action budget probing local construction sites.
        def _in_open_water(cur_st):
            if cur_st.get("in_water") is not True:
                return False
            px,py,pz=map(math.floor,cur_st["pos"])
            return all(read((px+dx,py,pz+dz)) in _WATER_PASSABLE for dx,dz in _DIRECTIONS.values())
        bare_swimmer=(not filler and not pick and st.get("in_water") is True) or _in_open_water(st)
        if bare_swimmer:
            rescued=seek_shore()
            if rescued:
                return rescued
        while trials<_WATER_TRIALS and _nav_remaining(ex)>=4:
            plans=candidates(st)
            if not plans:
                break
            _,kind,q,target,edits=plans[0]
            trials+=1
            progress.update(recovery_attempts=trials,recovery_strategy=kind,shore_target=list(target))
            before=st["pos"]
            try:
                if kind in ("cut","build"):
                    # Only begin one local terrain modification at a time.
                    for cell in edits:
                        st=observe()
                        occupied={(math.floor(st["pos"][0]),math.floor(st["pos"][1])+i,
                                   math.floor(st["pos"][2])) for i in (0,1)}
                        if (not breathable(st) or cell in occupied or not near(cell,st) or
                            escape_protected(ex.mc,cell) or
                            (kind=="cut" and cell in cache.water_supports) or _nav_remaining(ex)<2):
                            raise RuntimeError("unsafe_water_edit")
                        material=read(cell,True)
                        if kind=="cut":
                            if (material not in ESCAPE_ROCK|ESCAPE_SOIL|_WATER_FALLING or
                                progress["dug_blocks"]>=_WATER_DIGS or
                                read((cell[0],cell[1]+1,cell[2]),True) not in SHORE_FREE|{"water"}):
                                raise RuntimeError("unsafe_water_edit")
                            if material in ESCAPE_ROCK:
                                if not pick: raise RuntimeError("need_better_tool")
                                ex.call("/equip",{"item":pick,"slot":"hand"})
                            ex.call("/dig",{"pos":list(cell),"collect":True})
                            if read(cell,True) not in _WATER_PASSABLE:
                                raise RuntimeError("dig_unverified")
                            progress["dug_blocks"]+=1
                        else:
                            if material not in _WATER_PASSABLE or stock.get(filler,0)<=0 or progress["placed_blocks"]>=_WATER_PLACES:
                                raise RuntimeError("unsafe_water_edit")
                            cx,cy,cz=cell
                            supports=((cx,cy-1,cz),(cx+1,cy,cz),(cx-1,cy,cz),
                                      (cx,cy,cz+1),(cx,cy,cz-1))
                            if not any(solid(read(q,True)) for q in supports):
                                raise RuntimeError("no_support")
                            # Reserve the support before placing: the runner's
                            # concurrent safety checks must not clear recovery
                            # if the player lands on it during the call.
                            cache.water_supports.add(cell)
                            ex.call("/place",{"item":filler,"pos":list(cell)})
                            if read(cell,True)!=filler:
                                raise RuntimeError("placement_unverified")
                            stock[filler]-=1
                            progress["placed_blocks"]+=1
                        cache.clear_paths()
                    # Reobserve the two body cells after water/gravity updates.
                    if not all(read((q[0],q[1]+i,q[2]),True) in SHORE_FREE for i in (1,2)):
                        raise RuntimeError("water_step_not_clear")
                st=swim(st,target)
            except _Interrupted:
                raise
            except Exception as exc:
                cache.mark_block("water_"+kind,q,45)
                if kind=="cut" and progress["dug_blocks"]:
                    cache.mark_block("water_cut_column",(q[0],0,q[2]),45)
                progress["movement_error"]=_error(exc)
                if _error(exc) in ("unsafe_water_edit","no_support","need_better_tool") and not (
                        progress["dug_blocks"] or progress["placed_blocks"]):
                    st=observe()
                    continue
                # Mutations may have changed the world or the player's position.
                # Reobserve on the next decision rather than retrying blindly.
                return ex.end(False,progress,_error(exc))
            done=finish(st,kind)
            if done:
                return done
            cache.mark_block("water_"+kind,q,45)
            if kind=="cut":
                cache.mark_block("water_cut_column",(q[0],0,q[2]),45)
            # Real displacement requires a fresh plan; a brief bob is not progress.
            if math.hypot(st["pos"][0]-before[0],st["pos"][2]-before[2])>=.6:
                progress.update(navigation_status="progress",reached=False)
                return ex.end(True,progress)
            if kind in ("cut","build"):
                break
        # Stocked swimmers try a nearby verified construction route first.
        if not bare_swimmer:
            rescued=seek_shore()
            if rescued:
                return rescued
        if (trials<_WATER_TRIALS and _nav_remaining(ex)>=5 and filler and
                breathable(st) and not progress["dug_blocks"] and not progress["placed_blocks"] and
                st.get("in_water") is False and st.get("on_ground") is True and
                tuple(math.floor(v) for v in (st["pos"][0],st["pos"][1]-.05,st["pos"][2]))
                in cache.water_supports):
            cell=tuple(map(math.floor,st["pos"]))
            if not cache.block_blocked("water_pillar",cell):
                cache.water_supports.add(cell)
                vertical=_vertical_escape(ex,obs,st["pos"])
                if vertical:
                    progress.update(vertical,water_recovery=True,escaped_water=False,
                                    reached=False,navigation_status="progress",
                                    recovery_strategy="pillar",recovery_attempts=trials+1)
                    return ex.end(True,progress)
                cache.mark_block("water_pillar",cell,45)
        progress["detail"]="water_no_safe_exit"
        return ex.end(False,progress,"blocked_or_unreachable")
    except _Interrupted:
        progress["navigation_status"]="interrupted"
        return ex.end(False,progress,"interrupted_by_danger")
    except Exception as exc:
        progress["navigation_status"]="unknown"
        return ex.end(False,progress,_error(exc))
