"""Fast pure-Python 3D A* / BFS pathfinder over prefetched /get_section voxels.

Runs completely in memory (<5ms, zero extra HTTP) using LocalVoxelCache.
Respects Minecraft physics: 2-block headroom, solid dry footing, max +1 step-up,
max -2 safe step-down, avoids water/lava/void, treats 'occluded' as solid.
"""
from __future__ import annotations

import heapq
import math

_PASSABLE = frozenset((
    "air", "cave_air", "void_air", "short_grass", "tall_grass", "grass",
    "fern", "large_fern", "dead_bush", "dandelion", "poppy", "blue_orchid",
    "allium", "azure_bluet", "red_tulip", "orange_tulip", "white_tulip",
    "pink_tulip", "oxeye_daisy", "cornflower", "lily_of_the_valley",
    "torch", "wall_torch", "snow", "vine", "rail", "powered_rail",
    "sugar_cane", "wheat", "carrots", "potatoes", "beetroots",
    "pink_petals", "leaf_litter", "wildflowers",
))
_HAZARD = frozenset(("water", "flowing_water", "lava", "flowing_lava", "fire", "soul_fire", "magma_block", "cactus", "sweet_berry_bush"))
_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _is_passable(name: str | None) -> bool:
    return name in _PASSABLE


def _is_hazard(name: str | None) -> bool:
    return bool(name and (name in _HAZARD or "water" in name or "lava" in name))


def _is_solid_support(name: str | None) -> bool:
    return bool(name and not _is_passable(name) and not _is_hazard(name))


def _can_stand(voxels, x: int, y: int, z: int) -> bool:
    feet = voxels.get((x, y, z))
    head = voxels.get((x, y + 1, z))
    below = voxels.get((x, y - 1, z))
    return _is_passable(feet) and _is_passable(head) and _is_solid_support(below)


def _neighbors(voxels, cell: tuple[int, int, int]):
    x, y, z = cell
    for dx, dz in _DIRS:
        nx, nz = x + dx, z + dz
        # 1. Flat move (dy = 0)
        if _can_stand(voxels, nx, y, nz):
            yield (nx, y, nz), 1.0
            continue
        # 2. Step up (dy = +1): requires headroom at (x, y+2, z) and standing at (nx, y+1, nz)
        if _is_passable(voxels.get((x, y + 2, z))) and _can_stand(voxels, nx, y + 1, nz):
            yield (nx, y + 1, nz), 1.35
            continue
        # 3. Safe step down (dy = -1 or -2): requires passing through (nx, y+1, nz) and (nx, y, nz)
        if _is_passable(voxels.get((nx, y + 1, nz))) and _is_passable(voxels.get((nx, y, nz))):
            if _can_stand(voxels, nx, y - 1, nz):
                yield (nx, y - 1, nz), 1.15
            elif _is_passable(voxels.get((nx, y - 1, nz))) and _can_stand(voxels, nx, y - 2, nz):
                yield (nx, y - 2, nz), 1.4


def find_local_path(voxels, start_pos, goal_pos, *, reach_dist=2.5, max_expansions=320, max_range=14) -> list[tuple[int, int, int]] | None:
    """Find a dry, safe walkable 3D path from start_pos to within reach_dist of goal_pos.

    Returns a list of (x, y, z) cells if reachable in prefetched voxels, else None.
    """
    if not start_pos or not goal_pos or len(start_pos) != 3 or len(goal_pos) != 3:
        return None
    sx, sy, sz = math.floor(start_pos[0]), math.floor(start_pos[1]), math.floor(start_pos[2])
    gx, gy, gz = math.floor(goal_pos[0]), math.floor(goal_pos[1]), math.floor(goal_pos[2])
    start = (sx, sy, sz)
    if math.dist(start, (gx, gy, gz)) <= reach_dist:
        return [start]
    # Only run if start surroundings are actually known in cache
    if voxels.get(start) is None:
        return None

    pq = [(math.dist(start, (gx, gy, gz)), 0.0, start)]
    came_from: dict[tuple[int, int, int], tuple[int, int, int] | None] = {start: None}
    g_score: dict[tuple[int, int, int], float] = {start: 0.0}
    expansions = 0

    while pq and expansions < max_expansions:
        _, cur_g, cur = heapq.heappop(pq)
        if cur_g > g_score.get(cur, float("inf")) + 1e-6:
            continue
        if math.dist(cur, (gx, gy, gz)) <= reach_dist:
            path = []
            node = cur
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path
        expansions += 1
        for nxt, step_cost in _neighbors(voxels, cur):
            if abs(nxt[0] - sx) > max_range or abs(nxt[1] - sy) > max_range or abs(nxt[2] - sz) > max_range:
                continue
            ng = cur_g + step_cost
            if ng < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                came_from[nxt] = cur
                heapq.heappush(pq, (ng + math.dist(nxt, (gx, gy, gz)), ng, nxt))
    return None


def find_highest_walkable(voxels, start_pos, *, min_gain=2, max_expansions=320, max_range=14) -> tuple[int, int, int] | None:
    """BFS over prefetched 3D voxels to find the highest dry reachable cell (e.g. existing staircase/cave exit)."""
    if not start_pos or len(start_pos) != 3:
        return None
    sx, sy, sz = math.floor(start_pos[0]), math.floor(start_pos[1]), math.floor(start_pos[2])
    start = (sx, sy, sz)
    if voxels.get(start) is None:
        return None
    best = start
    visited = {start}
    queue = [(0, start)]
    expansions = 0
    while queue and expansions < max_expansions:
        _, cur = heapq.heappop(queue)
        if cur[1] > best[1]:
            best = cur
        expansions += 1
        for nxt, _ in _neighbors(voxels, cur):
            if nxt in visited:
                continue
            if abs(nxt[0] - sx) > max_range or abs(nxt[1] - sy) > max_range or abs(nxt[2] - sz) > max_range:
                continue
            visited.add(nxt)
            # Prioritize higher Y cells first
            heapq.heappush(queue, (-nxt[1], nxt))
    return best if best[1] >= sy + min_gain else None
