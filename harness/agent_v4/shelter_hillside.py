"""V5 shelter hillside: cohesive shelter operations."""
from __future__ import annotations

import math
import time

from .block_physics import is_canopy
from .home_memory import current_home, new_home, remember_home



def _try_hillside_shelter(ex, mc, here, stock, dimension, progress, deadline,
                         *, direction=None, seal=True):
    """Carve a verified 1x2x2 embedded refuge in a naturally enclosing bank."""
    from .mining import ESCAPE_ROCK
    from .skills_world import _nav_walk
    px, py, pz = (math.floor(v) for v in here)
    pick = next((t for t in ("diamond_pickaxe", "iron_pickaxe", "stone_pickaxe", "wooden_pickaxe") if stock.get(t, 0) > 0), None)
    shovel = next((t for t in ("diamond_shovel", "iron_shovel", "stone_shovel", "wooden_shovel") if stock.get(t, 0) > 0), None)
    falling = {"sand", "red_sand", "gravel"}
    cache_blk = {}

    def read(q):
        k = tuple(q)
        if k not in cache_blk:
            cache_blk[k] = _name(ex, list(k))
        return cache_blk[k]

    def diggable_hill(n):
        if not n or n in _AIR or n in _WET or n in falling or "lava" in n:
            return False
        if n in _SOIL:
            return True
        return bool(pick and n in ESCAPE_ROCK)

    def solid_shell(n):
        return bool(n and n not in _AIR and n not in _WET and n not in falling and "lava" not in n and not is_canopy(n))

    for facing, (dx, dz) in _DIR.items():
        if direction is not None and facing != direction:
            continue
        if time.monotonic() + 3 >= deadline:
            return None
        lx, lz = -dz, dx
        door = [px + dx, py, pz + dz]
        if not (solid_shell(read([door[0], py - 1, door[2]]))
                and diggable_hill(read([door[0], py, door[2]]))
                and diggable_hill(read([door[0], py + 1, door[2]]))
                and solid_shell(read([door[0], py + 2, door[2]]))):
            continue
        interior_cols = [(px + d * dx, pz + d * dz) for d in (2, 3)]
        ok_hill = True
        for cx, cz in interior_cols:
            if not (solid_shell(read([cx, py - 1, cz]))
                    and diggable_hill(read([cx, py, cz]))
                    and diggable_hill(read([cx, py + 1, cz]))
                    and solid_shell(read([cx, py + 2, cz]))):
                ok_hill = False
                break
        if not ok_hill:
            continue
        shell_checks = [(px + 4 * dx, pz + 4 * dz)]
        for d in (2, 3):
            shell_checks.append((px + d * dx - lx, pz + d * dz - lz))
            shell_checks.append((px + d * dx + lx, pz + d * dz + lz))
        if not all(solid_shell(read([sx, py + dy, sz])) for sx, sz in shell_checks for dy in (0, 1)):
            continue
        dig_list = [
            [door[0], py + 1, door[2]], [door[0], py, door[2]],
        ] + [[cx, py + dy, cz] for cx, cz in interior_cols for dy in (1, 0)]
        dug = 0
        for cell in dig_list:
            if time.monotonic() >= deadline:
                break
            mat = read(cell)
            if mat in _AIR:
                continue
            tool = shovel if mat in _SOIL else pick
            if tool:
                try:
                    ex.call("/equip", {"item": tool, "slot": "hand"})
                except Exception:
                    pass
            try:
                ex.call("/dig", {"pos": cell, "collect": True})
                if _name(ex,cell) not in _AIR:
                    progress.update(dug_blocks=dug,build_phase="excavation_unverified")
                    return None
                dug += 1
            except Exception:
                return None
        # A pre-existing empty pocket is valid too, provided the entire
        # enclosed room was verified after any excavation.
        if not all(read(q) in _AIR or _name(ex, q) in _AIR
                   for q in dig_list):
            return None
        center = [px + 2 * dx, py, pz + 2 * dz]
        approach = [px, py, pz]
        # Excavation alone is not a habitable, sealed home. Move inside and
        # verify the player's actual position before closing the entrance.
        destination=[center[0]+.5,py,center[2]+.5]
        end,err,verified,st=_nav_walk(ex,[here[0]+.5,here[1],here[2]+.5],
                                      destination,dimension,seconds=5,
                                      arrival_range=0,deadline=deadline)
        progress["dug_blocks"]=dug
        if (not verified or err or not isinstance(end,(list,tuple)) or
                math.dist(end,destination)>1.0 or
                any(st.get(k) for k in ("in_water","submerged","in_lava"))):
            progress["build_phase"]="excavated_entry_unverified"
            return None
        sealed=False
        if seal:
            live_stock,_=_stock(ex)
            cover=_material(live_stock)
            if cover and live_stock.get(cover,0)>=2:
                for dy in (0,1):
                    q=[door[0],py+dy,door[2]]
                    if _name(ex,q) not in _AIR:
                        break
                    ex.call("/place",{"item":cover,"pos":q})
                    if _name(ex,q)!=cover:
                        break
                else:
                    sealed=True
            if not sealed:
                progress["build_phase"]="excavated_unsealed"
                return None
        home = new_home(mc, center, facing, dimension)
        home["shelter_type"] = "hillside_dug_in"
        home["home_door_pos"] = door
        home["home_approach_pos"] = approach
        home["build_phase"] = "complete" if sealed else "unsealed"
        home["home_complete"] = sealed
        home["home_secure_now"] = sealed
        remember_home(mc, home)
        progress.update(
            shelter_type="hillside_dug_in",
            home_pos=center,
            door_pos=door,
            dug_blocks=dug,
            home_secure_now=sealed,
            build_phase=home["build_phase"],
        )
        return home
    return None

# Import the legacy entry module only after all symbols are defined.
# This keeps both direct submodule imports and historical re-exports valid.
from .shelter import (
    _AIR,
    _DIR,
    _SOIL,
    _WET,
    _material,
    _name,
    _stock,
)
