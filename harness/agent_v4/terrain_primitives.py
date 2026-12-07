"""Explicit, bounded terrain actions backed by verified ordinary player API."""
from __future__ import annotations

import math
import time

from .block_physics import is_passable, is_supportive, is_removable
from .cave_water import FILLERS
from .mining import ESCAPE_ROCK, ESCAPE_SOIL, escape_protected, escape_protection_reason
from .resource_eval import soft_vegetation
from .world_ops import best_tool, live_inventory, pick_filler

_DIRECTIONS = {"north":(0,-1),"south":(0,1),"east":(1,0),"west":(-1,0)}
_DANGEROUS = {"water","flowing_water","lava","flowing_lava","bubble_column",
              "sand","gravel","red_sand"}


def _safe_material(name):
    """Natural, removable body obstructions; never break constructed bases."""
    return bool(name and is_removable(name) and
                (name in ESCAPE_ROCK | ESCAPE_SOIL or
                 soft_vegetation(name) or name.endswith(("_log","_stem","_wood"))))


def _inventory(ex):
    return live_inventory(ex)


def clear_passage(ex, obs, args):
    from .skills_world import _pos3
    direction = args.get("direction")
    steps = args.get("steps",1)
    if direction not in _DIRECTIONS or type(steps) is not int or not 1 <= steps <= 4:
        return ex.end(False,error="invalid_args")
    dx,dz = _DIRECTIONS[direction]
    stock = _inventory(ex)
    moved=dug=placed=0
    last=None
    error=None
    deadline=ex.started+24
    for _ in range(steps):
        if time.monotonic()>=deadline-3:
            error="terrain_budget";break
        st=ex.call("/status",method="GET")
        pos=st.get("pos")
        if (not _pos3(pos) or st.get("busy") or st.get("ready") is False or
                st.get("in_water") or st.get("submerged") or st.get("in_lava")):
            error="unsafe_location";break
        x,y,z=map(math.floor,pos)
        target=(x+dx,y,z+dz)
        before={}
        def read(cell):
            if cell not in before:
                before[cell]=ex.call("/get_block",{"pos":list(cell)}).get("name")
            return before[cell]
        floor=(target[0],y-1,target[2])
        below=(target[0],y-2,target[2])
        roof=(target[0],y+2,target[2])
        names=[read(q) for q in (floor,below,roof,target,(target[0],y+1,target[2]))]
        if any(n is None or n in _DANGEROUS for n in names[2:]):
            error="hazard_or_unknown_overhead";break
        build=None
        if not is_supportive(names[0]):
            if names[0] is None or not is_passable(names[0]):
                error="unsafe_support";break
            # Attachment to the current known footing or a lower block.
            old_support=read((x,y-1,z))
            if not (is_supportive(old_support) or is_supportive(names[1])):
                error="unsupported_fill";break
            build=pick_filler(stock)
            if not build:
                error="missing_support_material";break
        cuts=[]
        for cell,material in ((target,names[3]),((target[0],y+1,target[2]),names[4])):
            if is_passable(material):
                continue
            protected=escape_protection_reason(ex.mc,cell)
            if protected:
                error="protected_support";break
            if not _safe_material(material):
                error="unremovable_obstruction";break
            cuts.append((cell,material))
        if error:break
        # Each write is followed by a fresh physical observation; writes
        # already invalidate the shared voxel cache in Minecraft.call.
        for cell,material in cuts:
            tool=best_tool(stock,material)
            if material in ESCAPE_ROCK and tool is None:
                error="need_better_tool";break
            if tool:ex.call("/equip",{"item":tool,"slot":"hand"})
            ex.call("/dig",{"pos":list(cell),"collect":True})
            if not is_passable(ex.call("/get_block",{"pos":list(cell)}).get("name")):
                error="dig_unverified";break
            dug+=1
        if error:break
        if build:
            ex.call("/place",{"item":build,"pos":list(floor)})
            if ex.call("/get_block",{"pos":list(floor)}).get("name")!=build:
                error="place_unverified";break
            stock[build]-=1;placed+=1
        goal=[target[0]+.5,y,target[2]+.5]
        # Let official Mineflayer A* execute the one-cell movement.
        ex.call("/move_to",{"x":goal[0],"y":goal[1],"z":goal[2],
                            "range":0,"allow_partial":False,"timeout":4500})
        actual=ex.call("/status",method="GET")
        end=actual.get("pos")
        if (not _pos3(end) or any(actual.get(k) for k in ("in_water","submerged","in_lava"))
                or math.dist(end,goal)>1.0):
            error="movement_unverified";break
        moved+=1;last=end
    progress={"action":"clear_passage","direction":direction,"requested_steps":steps,
              "steps_completed":moved,"dug_blocks":dug,"placed_blocks":placed,
              "to":last,"partial":moved!=steps,"movement_error":error}
    return ex.end(moved>0,progress,error or "blocked_or_unreachable" if moved==0 else None)


def pillar_up(ex,obs,args):
    from .skills_world import _vertical_escape, _pos3, _MiningWorldClient
    from .staircase import ascend_staircase
    from .reachability import cache_for
    from .reflex import item_counts
    height=args.get("height",2)
    if type(height) is not int or not 2<=height<=6:
        return ex.end(False,error="invalid_args")
    ex.nav_seconds=40
    st=ex.call("/status",method="GET")
    pos=st.get("pos")
    if (not _pos3(pos) or st.get("in_water") or st.get("in_lava")
            or st.get("submerged") or st.get("busy")):
        return ex.end(False,error="unsafe_location")
    # The prompt's inventory snapshot may predate another skill. Check the
    # actual live stock before the first block placement as well as between
    # pillar segments, so stale observations cannot authorize a blind write.
    obs={**obs,"inventory":ex.call("/inventory",method="GET").get("items") or []}
    total=dug=placed=0
    cleared=[]
    last_error=None
    origin=list(pos)
    while total<height and time.monotonic()-ex.started<ex.nav_seconds-4:
        result=_vertical_escape(ex,obs,pos,max_steps=min(3,height-total))
        if result:
            dug+=result.get("dug_blocks",0)
            placed+=result.get("placed_blocks",0)
            cleared.extend(result.get("dug_positions") or [])
            last_error=result.get("placement_error") or result.get("error")
        if not result or not result.get("steps_completed"):
            break
        total+=result["steps_completed"]
        pos=result["to"]
        if not _pos3(pos):
            break
        # The next segment must use the actual inventory, not stale obs.
        obs={**obs,"inventory":ex.call("/inventory",method="GET").get("items") or []}
    ascent=None
    vertical_error=last_error
    fallback_skipped_reason=None
    if total==0 and last_error=="blocked_by_self":
        # The official /place contract checks the bot's occupied cell after
        # goNear(), so a transient jump cannot guarantee same-column support.
        # Reuse the existing *physical* side-step stair executor, not another
        # blind place retry. It digs only validated dry cells and delegates
        # movement to the official Mineflayer A*.
        at=None
        for check_idx in range(2):
            if time.monotonic()>=ex.started+ex.nav_seconds-8:
                fallback_skipped_reason="navigation_budget"
                break
            live=ex.call("/status",method="GET")
            candidate=live.get("pos")
            if not _pos3(candidate) or live.get("ready") is False:
                fallback_skipped_reason="position_unverified"
                break
            if any(live.get(k) for k in ("in_water","submerged","in_lava")):
                fallback_skipped_reason="unsafe_location"
                break
            if not live.get("busy") and math.dist(candidate,origin)<.75:
                at=candidate
                break
            fallback_skipped_reason=("busy" if live.get("busy")
                                     else "jump_position_unstable")
            if check_idx==0:
                time.sleep(.15)
        if at is not None:
            fallback_skipped_reason=None
            obs={**obs,"inventory":ex.call("/inventory",method="GET").get("items") or []}
            ascent=ascend_staircase(
                _MiningWorldClient(ex),at,math.floor(origin[1])+height,
                item_counts(obs),cache_for(ex.mc,at),None,max_steps=height,
                protected=lambda q:escape_protected(ex.mc,q),
                deadline=ex.started+ex.nav_seconds-3)
            dug+=ascent.get("dug_blocks",0)
            placed+=ascent.get("placed_blocks",0)
            if ascent.get("ok") and ascent.get("steps_completed"):
                verified=ex.call("/status",method="GET")
                end=verified.get("pos")
                if (_pos3(end) and end[1]>origin[1]+.7 and
                        not any(verified.get(k) for k in ("in_water","submerged","in_lava"))):
                    total=ascent["steps_completed"]
                    pos=end
                    last_error=None
                else:
                    last_error="movement_unverified"
            else:
                # Keep the original API collision cause alongside the
                # independently verified lack of a lateral stair route.
                last_error=ascent.get("error") or vertical_error
    progress={"action":"pillar_up","height_requested":height,"steps_completed":total,
              "climbed":round(pos[1]-origin[1],2),"dug_blocks":dug,
              "dug_positions":cleared,"placed_blocks":placed,"to":pos,
              "partial":total<height,"placement_error":last_error,
              "vertical_placement_error":vertical_error,
              "stair_error":ascent.get("error") if ascent else None,
              "fallback_skipped_reason":fallback_skipped_reason,
              "detail":last_error if ascent else vertical_error,
              "ascent_method":"lateral_stair" if ascent else "vertical_support"}
    return ex.end(total>0 and pos[1]>origin[1]+.5,progress,
                  None if total>0 else last_error or "upward_path_blocked")
