"""Bounded, fluid-safe upward excavation with alternative candidates."""
import math
import time
from .mining import (AIR, PICKS, _block, _unsafe, plug_cave_water,
                     ESCAPE_ROCK, ESCAPE_SOIL, ESCAPE_SUPPORT)
from .cave_water import FILLERS


def ascend_staircase(client, pos, target_y, stock, cache, reflex_cb, max_steps=6,
                     allow_hand_dig=False, underground=False, protected=None, deadline=None,
                     hand_soil_only=False, prefer_dir=None):
    x,y,z=map(math.floor,pos)
    visited={(x,y,z)}
    result={"ok":False,"y_from":y,"y_to":y,"steps_completed":0,"visited_cells":[],
            "dug_blocks":0,"placed_blocks":0,"placed_supports":0,
            "candidate_failures":0,"error":None}
    requested_steps = max(1, int(max_steps))
    tool=next((name for name,_ in PICKS if stock.get(name,0)>0),None)
    stock=dict(stock)
    deadline=deadline if deadline is not None else time.monotonic()+20
    protected=protected or (lambda _:False)
    last_dir=prefer_dir
    def check():
        if time.monotonic()>=deadline:
            raise RuntimeError("navigation_budget")
        if reflex_cb is not None and reflex_cb():
            raise RuntimeError("interrupted_by_danger")
    def block(point,refresh=False):
        if time.monotonic()>=deadline:
            raise RuntimeError("navigation_budget")
        return _block(client,point,refresh=refresh)
    try:
        for _ in range(max(1,min(8,int(max_steps)))):
            if y>=target_y:
                break
            failed=set()
            advanced=False
            while len(failed)<4 and result["candidate_failures"]<4:
                check()
                options=[]
                tool_rejected=False
                roof=block((x,y+2,z))
                filler=next((name for name in FILLERS if stock.get(name,0)>0),None)
                for dx,dz in ((last_dir,) if last_dir else ((1,0),(0,1),(-1,0),(0,-1))):
                    nx,nz=x+dx,z+dz
                    if (nx,nz) in failed or (nx,y+1,nz) in visited:
                        continue
                    probe=[block((nx,y+h,nz)) for h in range(4)]
                    wet=next(((nx,y+h,nz) for h,c in enumerate(probe) if c and "water" in c),None)
                    if wet and underground and roof not in AIR and not _unsafe(roof) and not result.get("water_plug") and not any(protected((nx,y+h,nz)) for h in range(4)):
                        plug=plug_cave_water(client,(x,y,z),wet,stock,underground=True,
                                            tunnel_entrance=(nx,y+1,nz))
                        result["water_plug"]=plug
                        if plug["ok"] and plug["kind"]=="plug_spring":
                            probe=[block((nx,y+h,nz)) for h in range(4)]
                    if _unsafe(roof) or any(_unsafe(c) for c in probe) or probe[3] in {"sand","gravel","red_sand"}:
                        continue
                    build_pts=[]
                    if probe[0] in AIR:
                        if not filler or protected((nx,y,nz)):
                            continue
                        below1=block((nx,y-1,nz))
                        if below1 in ESCAPE_SUPPORT:
                            build_pts=[(nx,y,nz)]
                        elif (below1 in AIR and stock.get(filler,0)>=2 and
                              block((nx,y-2,nz)) in ESCAPE_SUPPORT and
                              not protected((nx,y-1,nz))):
                            build_pts=[(nx,y-1,nz),(nx,y,nz)]
                        else:
                            continue
                    elif probe[0] not in ESCAPE_SUPPORT and not probe[0].endswith("_planks"):
                        continue
                    edits=[((x,y+2,z),roof),((nx,y+1,nz),probe[1]),((nx,y+2,nz),probe[2])]
                    edits=[(point,material) for point,material in edits if material not in AIR]
                    if any(protected(point) or material not in ESCAPE_ROCK|ESCAPE_SOIL for point,material in edits):
                        continue
                    if any((material in ESCAPE_ROCK and not tool and not allow_hand_dig) or
                           (hand_soil_only and not tool and material not in ESCAPE_SOIL) or
                           (not tool and not allow_hand_dig) for _,material in edits):
                        tool_rejected=True
                        continue
                    if result["dug_blocks"]+len(edits)>36 or result["placed_blocks"]+len(build_pts)>24:
                        continue
                    pref=last_dir==(dx,dz)
                    score=len(edits)+len(build_pts)-(2 if pref else 0)
                    options.append((score,0 if pref else 1,nx,nz,edits,build_pts))
                if not options and last_dir:
                    ldx, ldz = last_dir
                    # Spiral/switchback: try 90° rotated headings when straight is blocked
                    last_dir = None
                    failed.add((x + ldx, z + ldz))
                    continue
                if not options:
                    if tool_rejected and not tool:
                        result["error"]="need_better_tool"
                    else:
                        result["error"]=("blocked_or_unreachable" if tool or filler or
                                         (allow_hand_dig and not hand_soil_only) else "need_better_tool")
                    break
                _,_,nx,nz,edits,build_pts=min(options)
                try:
                    for point,material in edits:
                        check()
                        if block(point)!=material:
                            raise RuntimeError("terrain_changed")
                        if tool:
                            client.call("/equip",{"item":tool,"slot":"hand"})
                        client.call("/dig",{"pos":list(point),"collect":True,"tool":tool or "hand"})
                        if block(point,refresh=True) not in AIR:
                            raise RuntimeError("dig_unverified")
                        result["dug_blocks"]+=1
                        if hasattr(cache, "clear_paths"):
                            cache.clear_paths()
                    for target in build_pts:
                        check()
                        if block(target) not in AIR:
                            raise RuntimeError("terrain_changed")
                        client.call("/place",{"item":filler,"x":target[0],"y":target[1],"z":target[2]})
                        if block(target,refresh=True)!=filler:
                            raise RuntimeError("placement_unverified")
                        stock[filler]-=1
                        result["placed_blocks"]+=1
                        result["placed_supports"]+=1
                        if hasattr(cache, "clear_paths"):
                            cache.clear_paths()
                    check()
                    end=(client.call("/move_to",{"x":nx,"y":y+1,"z":nz,"range":0,
                           "allow_partial":True,"timeout":min(6000,max(1000,int((deadline-time.monotonic())*1000)))})
                           .get("result") or {}).get("pos")
                    if not isinstance(end,list) or len(end)!=3 or end[1]<y+.7 or math.hypot(end[0]-nx-.5,end[2]-nz-.5)>1.6:
                        raise RuntimeError("upward_path_blocked")
                except Exception as exc:
                    code=str(getattr(exc,"code",None) or exc)
                    if code not in {"path_not_found","no_path","target_unreachable","upward_path_blocked",
                                    "blocked_or_unreachable","dig_unverified","placement_unverified",
                                    "terrain_changed","protected_region","out_of_reach","blocked_by_self",
                                    "place_failed","no_support","occupied","stalled","timeout"}:
                        raise
                    result["candidate_failures"]+=1
                    failed.add((nx,nz))
                    # Only try alternatives after verifying the previous action has stopped.
                    status=(client.call("/status",method="GET").get("result") or {})
                    end=status.get("pos")
                    if (status.get("busy") or status.get("ready") is False or status.get("in_water")
                            or not isinstance(end,list) or len(end)!=3):
                        raise RuntimeError(code)
                    if math.floor(end[1])<=y and (math.floor(end[0]),math.floor(end[2]))==(x,z):
                        result["error"]=code
                        continue
                    if end[1]<y+.7:
                        raise RuntimeError(code)
                last_dir=(nx-x,nz-z)
                x,y,z=map(math.floor,end)
                visited.add((x,y,z))
                result["visited_cells"].append([x,y,z])
                result["steps_completed"]+=1
                result["y_to"]=y
                result["error"]=None
                cache.position(end)
                advanced=True
                break
            if not advanced:
                break
    except Exception as exc:
        result["error"]=str(getattr(exc,"code",None) or exc)[:90] or "staircase_failed"
    result["ok"]=result["steps_completed"]>0
    remaining = max(0, min(requested_steps, max(0, math.ceil(target_y - result["y_to"]))))
    completed = remaining == 0
    result["requested_steps"] = requested_steps
    result["remaining_steps"] = remaining
    result["status"] = "completed" if completed else ("partial" if result["ok"] else "blocked")
    result["partial"] = result["status"] == "partial"
    return result
