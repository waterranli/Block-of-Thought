"""Shared, observation-aware voxel facts; the Minecraft client owns storage.

Name-only observed blocks are distinct from complete /get_block responses, so
harvest metadata is never invented. World writes invalidate both together.
Supports mc-agent-api v1.3.27+ POST /get_section (16x16x16 RLE anti-X-ray)
with transparent fallback to /get_block when unavailable.
"""
from __future__ import annotations

import math
import time


def _pos(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    try:
        if not all(type(v) in (int, float) and math.isfinite(v) for v in value):
            return None
        return tuple(math.floor(v) for v in value)
    except (TypeError, ValueError):
        return None


def decode_section_rle(result: dict) -> dict[tuple[int, int, int], str]:
    """Decode a /get_section result (encoding='rle' or 'flat', order='yzx') into {(x,y,z): name}."""
    if not isinstance(result, dict):
        return {}
    origin = result.get("origin")
    palette = result.get("palette")
    data = result.get("data")
    if (not isinstance(origin, (list, tuple)) or len(origin) != 3 or
            not isinstance(palette, list) or not isinstance(data, list)):
        return {}
    ox, oy, oz = int(origin[0]), int(origin[1]), int(origin[2])
    encoding = result.get("encoding", "rle")
    out: dict[tuple[int, int, int], str] = {}
    if encoding == "flat":
        for idx, p_idx in enumerate(data[:4096]):
            if isinstance(p_idx, int) and 0 <= p_idx < len(palette):
                name = palette[p_idx]
                if isinstance(name, str):
                    dy = (idx >> 8) & 15
                    dz = (idx >> 4) & 15
                    dx = idx & 15
                    out[(ox + dx, oy + dy, oz + dz)] = name
        return out
    idx = 0
    for run in data:
        if not isinstance(run, (list, tuple)) or len(run) != 2:
            continue
        p_idx, length = run[0], run[1]
        if not isinstance(p_idx, int) or not isinstance(length, int) or length <= 0:
            continue
        name = palette[p_idx] if 0 <= p_idx < len(palette) else None
        if isinstance(name, str):
            end = min(4096, idx + length)
            for i in range(idx, end):
                dy = (i >> 8) & 15
                dz = (i >> 4) & 15
                dx = i & 15
                out[(ox + dx, oy + dy, oz + dz)] = name
        idx += length
        if idx >= 4096:
            break
    return out


class LocalVoxelCache:
    """A thin view of Minecraft._block_cache, not a second conflicting cache."""

    def __init__(self, mc):
        self.mc = mc

    def _sec_map(self) -> dict:
        m = getattr(self.mc, "_agent_v4_section_blocks", None)
        if not isinstance(m, dict):
            m = {}
            try:
                setattr(self.mc, "_agent_v4_section_blocks", m)
            except Exception:
                pass
        return m

    def get(self, pos, *, fetch=False, allow_occluded=True):
        cell = _pos(pos)
        if cell is None:
            return None
        reader = getattr(type(self.mc), "cached_block_name", None)
        known = reader(self.mc, cell) if callable(reader) else None
        if not isinstance(known, str):
            sec_val = self._sec_map().get(cell)
            if isinstance(sec_val, str):
                ts_map = getattr(self.mc, "_agent_v4_section_ts", None)
                sec_key = (cell[0] >> 4, cell[1] >> 4, cell[2] >> 4)
                if not isinstance(ts_map, dict) or (time.monotonic() - ts_map.get(sec_key, 0.0)) <= 6.0:
                    known = sec_val
        if not isinstance(known, str):
            known = None
        if known == "occluded" and not allow_occluded:
            known = None
        if known is not None or not fetch:
            return known
        reply = self.mc.call("/get_block", {"pos": list(cell)})
        name = (reply.get("result") or {}).get("name") if isinstance(reply, dict) else None
        if isinstance(name, str):
            self.put(cell, name)
        return name

    def put(self, pos, name):
        cell = _pos(pos)
        if cell is None or not isinstance(name, str):
            return
        writer = getattr(type(self.mc), "remember_block_name", None)
        if callable(writer):
            writer(self.mc, cell, name)
        else:
            self._sec_map()[cell] = name

    def prefetch_sections(self, center, *, radius_blocks=5, ttl_s=4.0, max_sections=4) -> int:
        """Batch-fetch 16x16x16 sections around center via POST /get_section (1-2ms).

        Silently falls back when the server or mock client does not implement /get_section.
        Returns the number of sections freshly fetched.
        """
        cell = _pos(center)
        if cell is None or getattr(self.mc, "_get_section_unsupported", False):
            return 0
        caller = getattr(self.mc, "call", None)
        if not callable(caller):
            return 0
        x, y, z = cell
        cx, cy, cz = x >> 4, y >> 4, z >> 4
        targets = [(cx, cy, cz)]
        lx, ly, lz = x & 15, y & 15, z & 15
        if lx < radius_blocks:
            targets.append((cx - 1, cy, cz))
        elif lx > 15 - radius_blocks:
            targets.append((cx + 1, cy, cz))
        if lz < radius_blocks:
            targets.append((cx, cy, cz - 1))
        elif lz > 15 - radius_blocks:
            targets.append((cx, cy, cz + 1))
        if ly < radius_blocks:
            targets.append((cx, cy - 1, cz))
        elif ly > 15 - radius_blocks:
            targets.append((cx, cy + 1, cz))

        ts_map = getattr(self.mc, "_agent_v4_section_ts", None)
        if not isinstance(ts_map, dict):
            ts_map = {}
            try:
                setattr(self.mc, "_agent_v4_section_ts", ts_map)
            except Exception:
                pass
        now = time.monotonic()
        fetched = 0
        sec_map = self._sec_map()
        writer = getattr(type(self.mc), "remember_block_name", None)
        for sec in targets[:max_sections]:
            if now - ts_map.get(sec, 0.0) < ttl_s:
                continue
            try:
                rep = caller("/get_section", {"cx": sec[0], "cy": sec[1], "cz": sec[2], "encoding": "rle"})
            except Exception as exc:
                code = str(getattr(exc, "code", "") or exc).lower()
                if "not_found" in code or "404" in code or "unsupported" in code or "unknown" in code:
                    try:
                        setattr(self.mc, "_get_section_unsupported", True)
                    except Exception:
                        pass
                return fetched
            if not isinstance(rep, dict) or rep.get("ok") is False:
                err = rep.get("error") if isinstance(rep, dict) else {}
                code = str((err.get("code") if isinstance(err, dict) else err) or "").lower()
                if code in ("not_found", "unknown_endpoint", "unsupported"):
                    try:
                        setattr(self.mc, "_get_section_unsupported", True)
                    except Exception:
                        pass
                continue
            decoded = decode_section_rle(rep.get("result") or rep)
            if not decoded:
                continue
            # Store in dedicated section map (never flood 512-entry mc._block_cache)
            if len(sec_map) > 16384:
                sec_map.clear()
            sec_map.update(decoded)
            ts_map[sec] = now
            fetched += 1
        return fetched

    def warm(self, raw):
        """Seed only current, explicitly named observations; unknown stays unknown."""
        if not isinstance(raw, dict):
            return
        for block in (raw.get("visible_blocks") or []):
            if isinstance(block, dict):
                self.put(block.get("pos"), block.get("name"))
        for name, positions in ((raw.get("nearby") or {}).get("blocks") or {}).items():
            if not isinstance(positions, list):
                continue
            for pos in positions:
                self.put(pos, name)

    def invalidate(self, pos=None, radius=1):
        sec_map = self._sec_map()
        ts_map = getattr(self.mc, "_agent_v4_section_ts", None)
        invalidator = getattr(type(self.mc), "invalidate_block_cache", None)
        cell = _pos(pos)
        if pos is None:
            sec_map.clear()
            if isinstance(ts_map, dict):
                ts_map.clear()
            if callable(invalidator):
                invalidator(self.mc)
            return
        if cell is not None:
            for x in range(cell[0] - radius, cell[0] + radius + 1):
                for y in range(cell[1] - radius, cell[1] + radius + 1):
                    for z in range(cell[2] - radius, cell[2] + radius + 1):
                        sec_map.pop((x, y, z), None)
            if isinstance(ts_map, dict):
                ts_map.pop((cell[0] >> 4, cell[1] >> 4, cell[2] >> 4), None)
        if not callable(invalidator):
            return
        if cell is not None and radius == 1:
            invalidator(self.mc, cell)
        elif cell is not None:
            for x in range(cell[0] - radius, cell[0] + radius + 1):
                for y in range(cell[1] - radius, cell[1] + radius + 1):
                    for z in range(cell[2] - radius, cell[2] + radius + 1):
                        invalidator(self.mc, (x, y, z))


def voxels_for(mc):
    return LocalVoxelCache(mc)
