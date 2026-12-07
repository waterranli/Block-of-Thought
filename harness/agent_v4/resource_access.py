"""V5 resource access: extracted Layer-2 execution logic."""
from __future__ import annotations

from collections import Counter
import math
import re
import time

from .block_physics import is_supportive
from .reachability import cache_for
from .mining import (escape_protected, escape_protection_reason,
                     ESCAPE_ROCK, ESCAPE_SOIL)
from .cave_water import FILLERS
from .skills_world import _nav_ground, _Interrupted
from .resource_eval import DRY_PASSABLE, DROP_PASSABLE, RAY_PASSABLE, observed_material
from .resource_eval import (
    collection_cost, valid_position, preparation_budget, preparation_cost, access_score,
    drop_landing, soft_vegetation
)
from .world_ops import best_tool as _best_tool
from .voxel_cache import voxels_for


# Re-exports in legacy entry modules preserve old import paths.
from .resource_runtime import (
    _DROPS,
    _WET_BLOCKS,
    _access_block,
    _dry_state,
    _error,
    _inventory,
    _reflex,
    _resource_walk,
)


def _dig_stance_reachable(client, player, target):
    """A current, dry position can reach the target without moving exactly
    to the plan's nominal stand. This is NOT a pickup arrival predicate.
    """
    if not valid_position(player) or not valid_position(target):
        return False
    feet = tuple(math.floor(v) for v in player)
    q = tuple(target)
    eye = [player[0], player[1]+1.62, player[2]]
    goal = [v+.5 for v in q]
    if (q == (feet[0], feet[1]-1, feet[2]) or
            q in (feet, (feet[0], feet[1]+1, feet[2])) or
            escape_protected(client.mc, q) or math.dist(eye, goal) > 4.4):
        return False
    names = [_access_block(client, (feet[0], feet[1]+dy, feet[2]))
             for dy in (-1, 0, 1)]
    if not _nav_ground(names[0]) or any(n not in DRY_PASSABLE for n in names[1:]):
        return False
    ray = {tuple(math.floor(eye[j]+(goal[j]-eye[j])*i/12) for j in range(3))
           for i in range(1, 12)} - {q}
    return all(_access_block(client, cell) in RAY_PASSABLE for cell in ray)


def _access_plans(client, choices, player, stock, remaining, task, cache, deadline,
                  max_probes=24):
    """Plan only locally observable access, never a remote voxel oracle.

    The navigation executor approaches distant candidates first. Every edit
    is supported by fresh block facts and is revalidated by _prepare_access.
    """
    known = {}
    voxel_names = voxels_for(client.mc)
    probes = 0
    rejected = Counter()
    plans = []
    current = tuple(math.floor(v) for v in player)

    def read(q):
        nonlocal probes
        q = tuple(q)
        if q not in known:
            if time.monotonic() >= deadline:
                return None
            try:
                # Planning needs only a block name. Complete /get_block
                # harvest metadata is still fetched at execution time.
                cached = voxel_names.get(q)
                entry = getattr(client.mc, "_block_cache", {}).get(q)
                payload = (entry[1].get("result") if isinstance(entry, tuple)
                           and len(entry) == 2 and isinstance(entry[1], dict)
                           and not entry[1].get("_observation_only") else None)
                if cached is not None and isinstance(payload, dict):
                    # A waterlogged stair/slab/support is physically wet,
                    # even though its displayed material name is not water.
                    known[q] = observed_material(payload)
                elif cached is not None and (cached in
                        {"air", "cave_air", "void_air", "stone", "dirt",
                         "grass_block", "cobblestone", "deepslate",
                         "cobbled_deepslate"} or
                        cached.endswith(("_log", "_stem", "_ore"))):
                    known[q] = cached
                else:
                    # Cached voxel facts do not consume the *network* probe
                    # quota. Only a required block read spends this budget.
                    if probes >= max_probes:
                        return None
                    probes += 1
                    known[q] = _access_block(client, q)
            except Exception:
                known[q] = None
        return known[q]

    def solid(n):
        return is_supportive(n, allow_canopy=False)

    def center(q):
        return [q[0]+.5, q[1], q[2]+.5]

    def safe_cut(q, material):
        if (not material or material in DRY_PASSABLE and not soft_vegetation(material)
                or material in _WET_BLOCKS):
            return False
        if material in ("sand", "gravel", "red_sand") or "lava" in material:
            return False
        if q == (current[0], current[1]-1, current[2]) or escape_protected(client.mc, q):
            return False
        if not (soft_vegetation(material) or material in ESCAPE_ROCK | ESCAPE_SOIL):
            return False
        if material in ESCAPE_ROCK and not _best_tool(stock, material):
            return False
        roof = read((q[0], q[1]+1, q[2]))
        return bool(roof and roof not in _WET_BLOCKS and
                    roof not in ("sand", "red_sand", "gravel") and "lava" not in roof)

    # Distinct columns first: a high tree with many observed log segments
    # must not consume the budget before a neighboring accessible tree.
    columns = set()
    ordered = []
    for b in choices:
        if not valid_position(b.get("pos")):
            continue
        col=(b["pos"][0],b["pos"][2])
        if col not in columns:
            columns.add(col)
            ordered.append(b)
        if len(ordered)>=4:
            break
    nearby = ordered
    if len(nearby)>1:
        # A one-cell support sample identifies the simpler collection target
        # without exploring its remote stands or presumed pickup graph.
        support = {tuple(b["pos"]): solid(read((b["pos"][0],b["pos"][1]-1,b["pos"][2])))
                   for b in nearby}
        nearby.sort(key=lambda b:(not support[tuple(b["pos"])],
                                  collection_cost(player,b["pos"])))
    for block in nearby:
        if probes >= max_probes or time.monotonic() >= deadline:
            rejected["candidate_budget"] += 1
            break
        q = tuple(block.get("pos") or ())
        name = block.get("name")
        if len(q) != 3 or not name:
            continue
        if math.dist(player, [n+.5 for n in q]) > 4.5:
            rejected["needs_approach"] += 1
            continue
        # The gather planner must still enumerate a safe neighboring stand
        # for a resource underfoot. Blocking it here would mask the sidestep
        # branch and turn the minimal footing guard into another deadlock.
        if escape_protection_reason(client.mc, q) == "verified_route_support":
            rejected["protected_support"] += 1
            continue
        # A resource currently underfoot may be mined only AFTER the actor
        # walks onto an independently supported neighboring cell. Reject the
        # unsafe current stand below; do not condemn every alternative stand.
        if q == (current[0], current[1]-1, current[2]):
            rejected["requires_sidestep"] += 1
        tool = _best_tool(stock, name)
        if any(term in name for term in ("stone", "ore", "deepslate", "obsidian")) and not tool:
            rejected["missing_tool"] += 1
            continue
        if read(q) != name:
            rejected["resource_changed"] += 1
            continue
        top = read((q[0], q[1]+1, q[2]))
        if not top or top in _WET_BLOCKS or "lava" in top or top in ("sand", "gravel", "red_sand"):
            rejected["water_or_unknown_above"] += 1
            continue
        landing = drop_landing(q, read, solid, DROP_PASSABLE,
                               5 if name.endswith(("_log", "_stem")) else 3)
        catch = []
        if landing is None:
            below = (q[0],q[1]-1,q[2])
            filler = next((n for n in FILLERS if stock.get(n,0)>0 and n!=name),None)
            attached = any(solid(read((below[0]+dx,below[1],below[2]+dz)))
                           for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)))
            if (not filler or read(below) not in DRY_PASSABLE or not attached or
                    escape_protected(client.mc,below) or
                    math.dist(player,[below[0]+.5,below[1]+.5,below[2]+.5])>4):
                rejected["unsafe_drop_zone"] += 1
                continue
            catch = [("place",below,filler,None)]
            landing = [q[0]+.5,q[1],q[2]+.5]
        x, y, z = q
        candidate = [current] + [(x+dx, yy, z+dz)
                    for yy in (y, y-1, y+1)
                    for dx, dz in ((1,0), (-1,0), (0,1), (0,-1),
                                  (1,1), (1,-1), (-1,1), (-1,-1))]
        candidate = sorted(set(candidate), key=lambda c:
                           (c != current, collection_cost(player, center(c))))
        for c in candidate[:16]:
            if probes >= max_probes or time.monotonic() >= deadline:
                rejected["candidate_budget"] += 1
                break
            if (c == q or (c[0], c[1]+1, c[2]) == q or
                    (c[0],c[1]-1,c[2]) == q):
                continue
            # Drop landing is scored separately; a safe 3-4 block dig stance
            # must not be rejected only because pickup requires later movement.
            if abs(c[1]-player[1]) > 3:
                continue
            if math.dist([c[0]+.5, c[1]+1.62, c[2]+.5],
                         [x+.5, y+.5, z+.5]) > 4.4:
                rejected["dig_out_of_reach"] += 1
                continue
            if cache.path_blocked(player, center(c)):
                rejected["cached_path_blocked"] += 1
                continue
            if not solid(read((c[0], c[1]-1, c[2]))):
                rejected["no_safe_stance"] += 1
                continue
            edits = list(catch)
            for cell in (c, (c[0], c[1]+1, c[2])):
                material = read(cell)
                if material in DRY_PASSABLE:
                    continue
                if not safe_cut(cell, material):
                    rejected["stance_obstruction:"+str(material or "unknown")] += 1
                    edits = None
                    break
                edits.append(("dig", cell, material, _best_tool(stock, material)))
            if edits is None or len(edits) > 2:
                continue
            # A short eye-ray can expose a separate movable obstruction;
            # never excavate through a blind wall or protected home block.
            eye = [c[0]+.5, c[1]+1.62, c[2]+.5]
            goal = [x+.5, y+.5, z+.5]
            ray = {tuple(math.floor(eye[j]+(goal[j]-eye[j])*i/12) for j in range(3))
                   for i in range(1,12)}-{q}
            virtual = {p:("air" if op=="dig" else mat) for op,p,mat,_ in edits}
            blocked = [p for p in sorted(ray,key=lambda p:math.dist(eye,center(p)))
                       if (virtual[p] if p in virtual else read(p)) not in RAY_PASSABLE]
            if len(blocked) > 2:
                rejected["blocked_dig_ray"] += 1
                continue
            for cell in blocked:
                material = read(cell)
                if not safe_cut(cell, material):
                    rejected["blocked_dig_ray"] += 1
                    edits = None
                    break
                if cell not in virtual:
                    edits.append(("dig",cell,material,_best_tool(stock,material)))
            if edits is None:
                continue
            if edits and (any(math.dist([player[0],player[1]+1.62,player[2]],
                                       [p[0]+.5,p[1]+.5,p[2]+.5]) > 4 for _,p,_,_ in edits)
                          or len(edits) > 3):
                continue
            digs, places, seconds = preparation_budget(name)
            if (sum(e[0]=="dig" for e in edits)>digs or
                    sum(e[0]=="place" for e in edits)>places or
                    preparation_cost(edits,stock)>seconds):
                rejected["preparation_budget"] += 1
                continue
            plan = {"pos":list(q),"block":name,"item":_DROPS.get(name,name),
                    "tool":tool,"stand":center(c),
                    "prepare_stand":list(player) if edits else center(c),
                    "landing":landing,"pickup_stand":landing,
                    "edits":tuple(edits)}
            plan["estimate"] = access_score(plan,player,stock,task,remaining)
            if plan["estimate"]["worth_preparing"]:
                plans.append(plan)
            if len(plans) >= 4 and any(not p["edits"] for p in plans):
                break
        if plans:
            break
    plans.sort(key=lambda p:(-p["estimate"]["score"],len(p["edits"])))
    return plans,rejected,probes

def _prepare_access(client, plan, player, stock, reflex_cb, deadline, progress):
    """Execute only the exact costed edits, revalidating after each mutation."""
    def block(q):
        return _access_block(client,q)
    prep_start=time.monotonic()
    _,_,seconds=preparation_budget(plan["block"])
    prep_deadline=min(deadline,prep_start+seconds-progress.get("preparation_elapsed_s",0))
    last_accounted=prep_start
    edits=list(plan["edits"])
    target=plan.get("prepare_stand",player)
    if math.dist(player,target)>.55:
        st=_dry_state(client)
        player=_resource_walk(client,prep_start,st["pos"],target,st.get("dimension"),reflex_cb,prep_deadline)
    for i,(action,q,material,tool) in enumerate(edits[:3]):
        if _reflex(reflex_cb):raise RuntimeError("interrupted_by_danger")
        if prep_deadline-time.monotonic()<2 or preparation_cost(edits[i:],stock)>prep_deadline-time.monotonic():
            raise RuntimeError("preparation_budget")
        edit_cost=preparation_cost([edits[i]],stock)
        st=_dry_state(client)
        if (math.dist(st["pos"],player)>.6 or escape_protected(client.mc,q) or
            math.dist([player[0],player[1]+1.62,player[2]],[q[0]+.5,q[1]+.5,q[2]+.5])>4):
            raise RuntimeError("terrain_changed")
        current=tuple(math.floor(v) for v in st["pos"])
        if q==(current[0],current[1]-1,current[2]) or (
            q in (current,(current[0],current[1]+1,current[2])) and
            not (action=="dig" and material in DRY_PASSABLE and soft_vegetation(material))):
            raise RuntimeError("protected_support")
        if action=="dig":
            roof=block((q[0],q[1]+1,q[2]))
            if block(q)!=material or not roof or roof in ("sand","red_sand","gravel") or "water" in roof or "lava" in roof:
                raise RuntimeError("terrain_changed")
            # Verify the current support and the approach to this exact
            # obstruction before allowing an API mutation.
            if not _nav_ground(block((current[0],current[1]-1,current[2]))):
                raise RuntimeError("protected_support")
            eye=[player[0],player[1]+1.62,player[2]];goal=[v+.5 for v in q]
            ray={tuple(math.floor(eye[j]+(goal[j]-eye[j])*i/12) for j in range(3)) for i in range(1,12)}-{tuple(q)}
            if any(block(p) not in DRY_PASSABLE for p in ray):
                raise RuntimeError("preparation_ray_blocked")
            if tool:client.call("/equip",{"item":tool,"slot":"hand"})
            _collect_val = bool(isinstance(material, str) and (material.endswith(("_log", "_stem", "_ore")) or material in {"cobblestone", "cobbled_deepslate"}))
            client.call("/dig",{"pos":list(q),"collect":_collect_val})
            if block(q)==material or block(q) not in DRY_PASSABLE:raise RuntimeError("dig_unverified")
            progress["preparation_dug"]+=1
            cleared=progress.setdefault("cleared_obstructions",{})
            cleared[material]=cleared.get(material,0)+1
        else:
            if (stock[material]<=0 or block(q) not in DRY_PASSABLE or
                not any(_nav_ground(block((q[0]+dx,q[1]+dy,q[2]+dz))) for dx,dy,dz in
                        ((0,-1,0),(1,0,0),(-1,0,0),(0,0,1),(0,0,-1)))):
                raise RuntimeError("terrain_changed")
            client.call("/place",{"item":material,"pos":list(q)})
            if block(q)!=material:raise RuntimeError("placement_unverified")
            stock[material]-=1
            progress["preparation_placed"]+=1
        cache_for(client.mc).terrain_changed(q,prepared=True)
        # Recompute remaining material cost and actual time. No automatic
        # extension of the initial economic/safety budget.
        now=time.monotonic()
        progress["preparation_elapsed_s"]=round(progress.get("preparation_elapsed_s",0)+
                                                now-last_accounted,3)
        last_accounted=now
        progress["preparation_cost_actual"]=round(progress.get("preparation_cost_actual",0)+
                                                   edit_cost,3)

def _recover_pickup(client, start, wanted, stock, player, dimension, reflex_cb, deadline, progress):
    if deadline-time.monotonic()<2:
        progress["pickup_error"]="pickup_budget";return stock
    cache=cache_for(client.mc,player)
    progress.setdefault("pickup_recovery_attempts",0)
    begin=time.monotonic()
    reasons=Counter(progress.get("pickup_rejections",{}))
    matching=[]
    # Even a visible non-matching drop must not suppress the observation window.
    for poll in range(4):
        if deadline-time.monotonic()<2 or _reflex(reflex_cb):break
        current=_inventory(client)
        if any(current[n]>stock[n] for n in wanted):return current
        drops=(client.call("/get_entities",{"radius":8,"types":["item"]}).get("result") or {}).get("entities") or []
        progress["pickup_candidates"]=len(drops)
        matching=[]
        for d in drops:
            if not isinstance(d,dict) or type(d.get("id")) is not int or not valid_position(d.get("pos")):
                reasons["invalid_entity"]+=1;continue
            item=re.fullmatch(r"([a-z0-9_]+?)x[0-9]+",str(d.get("item") or ""))
            item=item.group(1) if item else d.get("item")
            if item not in wanted or cache.entity_blocked(d["id"]):continue
            matching.append(d)
        if matching:break
        if poll<3:time.sleep(.25)
    progress["pickup_wait_ms"]=round(1000*(time.monotonic()-begin))
    progress["pickup_matched_entities"]=len(matching)
    progress["visible_drop_positions"] = [
        {"id": d["id"], "pos": list(d["pos"])} for d in matching[:3]]
    def stand(q):
        names=[_access_block(client,(q[0],q[1]+h,q[2])) for h in (-1,0,1)]
        if not _nav_ground(names[0]):reasons["pickup_support:"+str(names[0] or "unknown")]+=1
        for n in names[1:]:
            if n not in DRY_PASSABLE:reasons["pickup_obstruction:"+str(n or "unknown")]+=1
        return _nav_ground(names[0]) and all(n in DRY_PASSABLE for n in names[1:])
    for d in sorted(matching,key=lambda d:collection_cost(player,d["pos"]))[:3]:
        visited=set()
        # Item entities can drift in water. Reobserve the same public entity
        # after each attempted stand rather than chasing its old coordinates.
        for _ in range(4):
            if (deadline-time.monotonic()<2 or _reflex(reflex_cb) or
                    progress["pickup_recovery_attempts"]>=4):break
            q=tuple(math.floor(v) for v in d["pos"])
            cells=[(q[0]+dx,q[1]+dy,q[2]+dz)
                   for dx,dz in ((0,0),(1,0),(-1,0),(0,1),(0,-1))
                   for dy in (0,-1,1)]
            cells.sort(key=lambda c:(math.dist(d["pos"],[c[0]+.5,c[1],c[2]+.5]),
                                      math.dist(player,[c[0]+.5,c[1],c[2]+.5])))
            choice=None
            for c in cells:
                if c in visited:continue
                target=[c[0]+.5,c[1],c[2]+.5]
                if (abs(target[1]-player[1])>2 or
                        math.dist(target,d["pos"])>1.55 or math.dist(player,target)>6):
                    reasons["pickup_geometry"]+=1;continue
                if not stand(c):reasons["unsafe_pickup_stance"]+=1;continue
                choice=(c,target)
                break
            if choice is None:break
            c,target=choice
            visited.add(c)
            progress["pickup_recovery_attempts"]+=1
            try:
                player=_resource_walk(client,start,player,target,dimension,reflex_cb,deadline)
                # A move response may be near a stand but not the predicted
                # exact position. Reject wet postures before another move.
                actual=_dry_state(client)
                player=actual["pos"]
                checks=progress.setdefault("pickup_stand_checks",[])
                if len(checks)<8:
                    checks.append({"player":list(player),"drop":list(d["pos"]),
                                   "distance":round(math.dist(player,d["pos"]),2)})
                # Freshly dug items have a pickup delay; 250ms was too short
                # to reliably observe collection even at a valid dry stand.
                time.sleep(min(.6,max(0,deadline-time.monotonic()-1)))
                current=_inventory(client)
                if any(current[n]>stock[n] for n in wanted):
                    progress["pickup_verified_gain"]={n:current[n]-stock[n] for n in wanted if current[n]>stock[n]}
                    progress["pickup_rejections"]=dict(reasons)
                    return current
                fresh=(client.call("/get_entities",{"radius":8,"types":["item"]}).get("result") or {}).get("entities") or []
                updated=next((e for e in fresh if isinstance(e,dict) and
                              e.get("id")==d["id"] and valid_position(e.get("pos"))),None)
                if updated is not None:
                    d=updated
                    progress["pickup_reobservations"]=progress.get("pickup_reobservations",0)+1
            except _Interrupted:raise
            except Exception as exc:
                reason=_error(exc);reasons[reason]+=1
                if reason not in ("path_not_found","cached_path_blocked","pickup_stance_unreached","blocked_or_unreachable"):
                    raise
                player=_dry_state(client)["pos"]
                # An unreachable stand does not imply the whole drop is lost.
                continue
        cache.mark_entity(d["id"],ttl=15)
    if not matching:reasons["no_matching_drop"]+=1
    progress["pickup_rejections"]=dict(reasons)
    return _inventory(client)
