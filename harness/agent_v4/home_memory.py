"""Small, scoped, atomic home-state persistence for the V4 Minecraft agent."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

SCHEMA_VERSION = 1
BLUEPRINT_VERSION = "v4.8-5x5x3"
_KEY = "_agent_v4_home_state"


def _point(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 3 or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
        return None
    return [math.floor(x) for x in value]


def _identity(mc):
    """Avoid sharing state across different API servers and agent accounts.

    A real client exposes `base`; an explicitly named bot is preferable for
    multi-bot experiments. Fake clients without identity remain memory-only.
    """
    server = os.getenv("AIA_MC_WORLD_ID") or getattr(mc, "base", None)
    bot = (os.getenv("AIA_MC_BOT_ID") or getattr(mc, "_agent_v4_bot_id", None)
           or getattr(mc, "username", None) or "primary")
    if not isinstance(server, str) or not server:
        return None
    return str(bot), server


def _file(mc):
    identity = _identity(mc)
    if not identity:
        return None
    digest = hashlib.sha256("\0".join(identity).encode()).hexdigest()[:24]
    directory = Path(os.getenv("AIA_MC_HOME_STATE_DIR", "runs/home_memory"))
    return directory / f"home-{digest}.json"


def _valid(data, dimension=None):
    if (not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or
            data.get("blueprint_version") != BLUEPRINT_VERSION or
            _point(data.get("home_pos")) is None):
        return False
    if dimension not in (None, "unknown") and data.get("dimension") not in (None, "unknown", dimension):
        return False
    return True


def current_home(mc, dimension=None):
    cached = getattr(mc, _KEY, None)
    if _valid(cached, dimension):
        return cached
    path = _file(mc)
    if path and path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError):
            return None
        if _valid(data, dimension):
            data.setdefault("chest_ledger", {})
            data.setdefault("pois", [])
            # A saved house is not proof that the physical world still matches.
            data["_needs_world_validation"] = True
            data["home_secure_now"] = False
            setattr(mc, _KEY, data)
            mc._agent_v4_home_pos = list(data["home_pos"])
            return data
    return None


def remember_home(mc, home):
    """Update memory first; persist only when the runtime has stable identity."""
    record = dict(home)
    record["schema_version"] = SCHEMA_VERSION
    record["blueprint_version"] = BLUEPRINT_VERSION
    record.setdefault("chest_ledger", {})
    record.setdefault("pois", [])
    identity = _identity(mc)
    if identity:
        record.setdefault("bot_id", identity[0])
        record.setdefault("server_id", identity[1])
    if not isinstance(record["chest_ledger"], dict) or not isinstance(record["pois"], list):
        raise ValueError("invalid_memory_extension")
    if not _valid(record):
        raise ValueError("invalid_home_state")
    setattr(mc, _KEY, record)
    mc._agent_v4_home_pos = list(record["home_pos"])
    path = _file(mc)
    if path is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", delete=False) as f:
            temporary = Path(f.name)
            json.dump({k: v for k, v in record.items() if not k.startswith("_")}, f,
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        return True
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def new_home(mc, pos, direction, dimension="overworld"):
    center = _point(pos)
    if center is None:
        raise ValueError("invalid_home_position")
    directions = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}
    if direction not in directions:
        raise ValueError("invalid_door_direction")
    dx, dz = directions[direction]
    x, y, z = center
    return {
        "schema_version": SCHEMA_VERSION, "blueprint_version": BLUEPRINT_VERSION,
        "dimension": dimension, "home_pos": center, "orientation": direction,
        "home_door_pos": [x + dx * 2, y, z + dz * 2],
        "home_approach_pos": [x + dx * 3, y, z + dz * 3],
        "home_inside_pos": [x + dx, y, z + dz],
        "build_phase": "walls", "home_complete": False, "home_secure_now": False,
        "home_door_installed": False,
        "ever_complete": False, "blocked_attempts": 0, "foundation_edits": [],
        "placed": {}, "home_stations": {}, "home_missing_stations": [
            "crafting_table", "furnace", "chest", "bed", "torch"],
        "respawn_attempted": False, "respawn_bound": False,
        "respawn_binding_status": "unknown", "shaft_entry_pos": None,
        "chest_ledger": {}, "pois": [],
    }
