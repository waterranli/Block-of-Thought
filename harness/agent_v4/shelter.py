"""V5 shelter entry point: hillside dug-in cave + emergency burrow + read-only enclosure checks."""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

_DIR = {"south": (0, 1), "north": (0, -1), "east": (1, 0), "west": (-1, 0)}
_AIR = {
    "air", "cave_air", "void_air", "short_grass", "tall_grass", "snow",
    "fern", "large_fern", "dandelion", "poppy", "blue_orchid", "allium",
    "azure_bluet", "red_tulip", "orange_tulip", "white_tulip", "pink_tulip",
    "oxeye_daisy", "cornflower", "lily_of_the_valley", "pink_petals",
    "dead_bush", "vine", "leaf_litter", "wildflowers",
}
_WET = {"water", "flowing_water", "lava", "flowing_lava", "bubble_column"}
_UNSAFE = _WET
_MATERIALS = ("cobblestone", "cobbled_deepslate", "dirt", "andesite", "diorite", "granite")
_SOIL = {"dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "mycelium"}
STATIONS = ("crafting_table", "furnace", "chest", "bed", "torch")
BLUEPRINT_BLOCKS = 55
START_BLOCKS = 60

_BURROW_GROUND = {
    "dirt", "grass_block", "coarse_dirt", "podzol", "mycelium",
    "rooted_dirt", "mud", "clay", "stone", "andesite", "granite", "diorite",
}
_NIGHT_DIRS = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}
_NIGHT_AIR = {"air", "cave_air"}
_NIGHT_LIGHT = {"torch", "wall_torch"}
_NIGHT_STATIONS = {"crafting_table", "furnace", "chest"}
_NIGHT_SOLID = (_BURROW_GROUND - {"mud"}) | {
    "deepslate", "cobbled_deepslate", "cobblestone", "tuff", "calcite",
    "sandstone", "red_sandstone", "stone_bricks", "terracotta", "bedrock",
    "coal_ore", "deepslate_coal_ore", "iron_ore", "deepslate_iron_ore",
}
_REFUGE_DIRT_DROPS = frozenset({"dirt", "grass_block", "coarse_dirt", "podzol", "mycelium"})


def _position(pos):
    if (not isinstance(pos, (list, tuple)) or len(pos) != 3 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in pos)):
        return None
    return [math.floor(v) for v in pos]


def _building_item(name):
    return isinstance(name, str) and (name in _MATERIALS or name.endswith("_planks"))


def building_stock(counts):
    return sum(n for item, n in counts.items() if _building_item(item))


def _name(ex, pos):
    from .world_ops import read_block
    return read_block(ex, pos)


def _block(ex, pos):
    from .world_ops import read_block
    return read_block(ex, pos)


def _stock(ex):
    from .world_ops import live_inventory
    counts = live_inventory(ex)
    return counts, building_stock(counts)


def _material(stock):
    for name in (*_MATERIALS, *sorted(k for k in stock if k.endswith("_planks"))):
        if stock.get(name, 0) > 0:
            return name
    return None


def _refuge_stock(ex):
    from .world_ops import live_inventory
    return Counter(live_inventory(ex))


def _cover_item(stock, needed):
    from .world_ops import best_tool
    choices = ["dirt", *[n for n in sorted(stock) if n.endswith("_planks")],
               "cobblestone", "cobbled_deepslate", "stone"]
    return next((n for n in choices if stock[n] >= needed and
                 (n == "dirt" or n.endswith("_planks") or best_tool(stock, "stone"))), None)


def _immediate_environment_danger(player):
    return any(player.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire"))


def _emergency_marker(mc):
    marker = getattr(mc, "_agent_v4_emergency_shelter", None)
    path = getattr(mc, "_agent_v4_shelter_file", None)
    if marker is None and path and not getattr(mc, "_agent_v4_shelter_loaded", False):
        mc._agent_v4_shelter_loaded = True
        try:
            loaded = json.loads(Path(path).read_text(encoding="utf-8"))
            pos, roof = _position(loaded.get("pos")), _position(loaded.get("roof"))
            expected_roof = ([pos[0], pos[1] + 2, pos[2]]
                             if pos and loaded.get("kind") == "pocket" else
                             [pos[0], pos[1] - 1, pos[2]] if pos else None)
            if (pos and roof and type(loaded.get("sealed")) is bool and
                    type(loaded.get("surface_y")) is int and
                    pos[1] == loaded["surface_y"] and roof == expected_roof):
                marker = loaded
                mc._agent_v4_emergency_shelter = marker
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    return marker if isinstance(marker, dict) else None


def _save_emergency_shelter(mc, marker):
    path = getattr(mc, "_agent_v4_shelter_file", None)
    if not path:
        return
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix="shelter_", delete=False) as tmp:
        json.dump(marker, tmp)
        staged = tmp.name
    os.replace(staged, path)


def clear_emergency_shelter(mc):
    if hasattr(mc, "_agent_v4_emergency_shelter"):
        delattr(mc, "_agent_v4_emergency_shelter")
    path = getattr(mc, "_agent_v4_shelter_file", None)
    if path:
        Path(path).unlink(missing_ok=True)


from .shelter_geometry import (
    _boundary,
    _night_cells,
    _night_interior,
    _night_solid,
    _read,
    _root,
    _shift,
    _walk_distances,
    emergency_space,
)
from .shelter_hillside import _try_hillside_shelter
from .shelter_emergency import (
    _emergency_burrow,
    _refuge_plan,
    emerge_emergency,
    in_sealed_night_burrow,
    setup_shelter,
    should_wait_underground_night,
)
