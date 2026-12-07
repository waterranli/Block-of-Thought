"""Lightweight 3D breadcrumb trail, protected stair treads, and in-place loop detection."""
from __future__ import annotations

import math


class TrailMemory:
    def __init__(self):
        self.trail: list[list[float]] = []
        self.protected_treads: set[tuple[int, int, int]] = set()
        self.recent_positions: list[list[float]] = []
        self.recent_progress_sigs: list[tuple] = []

    def clear(self):
        self.trail.clear()
        self.protected_treads.clear()
        self.recent_positions.clear()
        self.recent_progress_sigs.clear()

    def record_trail(self, pos, *, on_ground=True, in_water=False, progress_sig=None, is_underground=None):
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            return
        pt = [round(float(pos[0]), 2), round(float(pos[1]), 2), round(float(pos[2]), 2)]
        self.recent_positions.append(pt)
        if len(self.recent_positions) > 12:
            self.recent_positions = self.recent_positions[-12:]
        if progress_sig is not None:
            self.recent_progress_sigs.append(progress_sig)
            if len(self.recent_progress_sigs) > 12:
                self.recent_progress_sigs = self.recent_progress_sigs[-12:]
        if not on_ground or in_water:
            return
        for idx in range(len(self.trail) - 2, -1, -1):
            if math.dist(self.trail[idx], pt) <= 2.2:
                self.trail = self.trail[:idx + 1]
                break
        if not self.trail or math.dist(self.trail[-1], pt) >= 3.0:
            self.trail.append(pt)
            if len(self.trail) > 120:
                self.trail = self.trail[-120:]
        if (is_underground is True) or (is_underground is None and pt[1] < 62.0):
            tread = (math.floor(pt[0]), math.floor(pt[1]) - 1, math.floor(pt[2]))
            self.protected_treads.add(tread)
            if len(self.protected_treads) > 240:
                self.protected_treads.pop()

    def is_protected_tread(self, cell) -> bool:
        if not isinstance(cell, (list, tuple)) or len(cell) != 3:
            return False
        return (math.floor(cell[0]), math.floor(cell[1]), math.floor(cell[2])) in self.protected_treads

    def breadcrumb_return_hops(self, pos, *, max_hops=6):
        if not self.trail or not isinstance(pos, (list, tuple)) or len(pos) != 3:
            return []
        best_idx = min(range(len(self.trail)), key=lambda i: math.dist(self.trail[i], pos))
        if math.dist(self.trail[best_idx], pos) > 10.0:
            return []
        hops = []
        last = list(pos)
        for idx in range(best_idx - 1, -1, -1):
            cand = self.trail[idx]
            if cand[1] < pos[1] - 1.0:
                continue
            if math.dist(last, cand) >= 4.5 or idx == 0:
                hops.append(list(cand))
                last = cand
                if len(hops) >= max_hops:
                    break
        return hops

    def detect_loop(self, min_steps=8, max_radius=4.0, max_dy=1.5):
        if len(self.recent_positions) < min_steps:
            return None
        win = self.recent_positions[-min_steps:]
        xs, ys, zs = [p[0] for p in win], [p[1] for p in win], [p[2] for p in win]
        radius = 0.5 * math.hypot(max(xs) - min(xs), max(zs) - min(zs))
        if radius < max_radius and (max(ys) - min(ys)) <= max_dy:
            # Suppress false positives when the agent is productively crafting/smelting/mining ores.
            if len(self.recent_progress_sigs) >= min_steps:
                sigs = self.recent_progress_sigs[-min_steps:]
                if sigs[0] != sigs[-1]:
                    return None
            return {"steps": min_steps, "radius_m": round(radius, 2),
                    "hint": "oscillating_in_place_change_strategy_or_explore_up"}
        return None


def trail_for(mc) -> TrailMemory:
    mem = getattr(mc, "_agent_v4_trail", None)
    if not isinstance(mem, TrailMemory):
        mem = TrailMemory()
        setattr(mc, "_agent_v4_trail", mem)
    return mem
