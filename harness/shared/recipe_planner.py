"""Vanilla 1.21.11 crafting dependency graph and live resource ledger.

Recipes are bundled locally and never fetched from a game server. The model
proposes targets, but cannot fabricate ingredients or stock.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import re
from collections import Counter

ITEM_RE = re.compile(r"^[a-z][a-z0-9_]{0,79}$")
MAX_TARGETS = 8
MAX_DEPTH = 12


@lru_cache(maxsize=1)
def _static_recipes() -> dict:
    data = json.loads(Path(__file__).with_name("recipes_1_21_11.json").read_text(encoding="utf-8"))
    if data.get("version") != "1.21.11" or not isinstance(data.get("items"), dict):
        raise ValueError("invalid_static_recipe_catalog")
    return data


def inventory_stock(observation: dict) -> Counter:
    result = Counter()
    for row in observation.get("inventory") or []:
        if isinstance(row, dict) and isinstance(row.get("name"), str):
            result[row["name"]] += max(0, int(row.get("count") or 0))
    return result


def normalize_targets(raw: dict) -> tuple[dict, Counter, dict | None]:
    """Pro's first pass has goals, not guessed intermediate recipe steps."""
    if not isinstance(raw, dict) or not isinstance(raw.get("phase"), str) or not isinstance(raw.get("objective"), str):
        raise ValueError("invalid_preliminary_phase")
    activity = raw.get("activity", "produce")
    if activity not in {"produce", "observe", "explore", "forage", "sleep"}:
        raise ValueError("invalid_phase_activity")
    items = raw.get("targets", [])
    if not isinstance(items, list) or len(items) > MAX_TARGETS:
        raise ValueError("invalid_preliminary_targets")
    targets = Counter()
    for row in items:
        if (not isinstance(row, dict) or not isinstance(row.get("item"), str) or
                not ITEM_RE.fullmatch(row["item"]) or type(row.get("count")) is not int or
                not 1 <= row["count"] <= 64):
            raise ValueError("invalid_target_item")
        targets[row["item"]] += row["count"]
    build = raw.get("build")
    if build is not None:
        if (not isinstance(build, dict) or build.get("skill") not in {"build_wall", "build_shelter"} or
                not isinstance(build.get("item"), str) or
                not ITEM_RE.fullmatch(build["item"])):
            raise ValueError("invalid_build_intent")
        if build["skill"] == "build_shelter":
            # Existing verified blocks will be reused by the execution Skill.
            targets[build["item"]] += 23
        else:
            # A wall may already have two or three blocks. The code Skill
            # performs real block probes; do not invent a 3-block deficit.
            build = {**build, "length": 3}
    if not targets and build is None and activity == "produce":
        raise ValueError("preliminary_without_targets_or_build")
    return {"phase": raw["phase"], "objective": raw["objective"], "activity": activity}, targets, build


class RecipeCatalog:
    def __init__(self, mc, observation: dict):
        # Keep the constructor signature for existing callers. No network
        # request is made, even when mc is a live official API client.
        self.entries: dict[str, dict] = {}
        self.selected: dict[str, dict] = {}
        self.stock = inventory_stock(observation)
        self.visible = Counter(block.get("name") for block in observation.get("visible_blocks") or []
                               if isinstance(block, dict) and isinstance(block.get("name"), str))
        self.version = "1.21.11"

    def _pick(self, variants: list[dict]) -> dict:
        def score(variant):
            ingredients = variant["ingredients"]
            stock_score = sum(min(self.stock.get(k, 0), n) * 10 for k, n in ingredients.items())
            local_score = sum(min(self.visible.get(k, 0), n) * 2 for k, n in ingredients.items())
            log_score = sum(
                min(self.stock.get(k[:-7] + "_log", 0) * 4, n) * 8 +
                (4 if self.visible.get(k[:-7] + "_log", 0) else 0)
                if k.endswith("_planks") else 0
                for k, n in ingredients.items()
            )
            default = sum(1 for k in ingredients if k in {"oak_planks", "oak_log", "cobblestone"})
            return (stock_score + local_score + log_score + default, default)
        return max(variants, key=score)

    def load(self, targets) -> None:
        static = _static_recipes()
        known = set(static["known_items"])
        frontier = set(targets)
        for _ in range(MAX_DEPTH):
            needed = sorted(n for n in frontier if n not in self.entries)
            if not needed:
                return
            frontier = set()
            for item in needed:
                entry = static["items"].get(item)
                if entry is None:
                    entry = {"status": "no_crafting_recipe" if item in known else "unknown_item",
                             "variants": []}
                self.entries[item] = entry
                variants = entry["variants"]
                if variants:
                    chosen = self._pick(variants)
                    self.selected[item] = chosen
                    frontier.update(chosen["ingredients"])
        if any(item not in self.entries for item in frontier):
            raise ValueError("recipe_dependency_depth_exceeded")

    def get(self, name: str) -> dict | None:
        return self.selected.get(name)


class ResourceLedger:
    """Recomputed from *observed* inventory, never predicted action success."""
    def __init__(self, catalog: RecipeCatalog, target_items: Counter, observation: dict,
                 *, build: dict | None = None):
        self.catalog = catalog
        self.target_items = Counter(target_items)
        self.build = build
        self.revision = 0
        self.snapshot: dict = {}
        self.refresh(observation)

    def _compute(self, stock: Counter, requirements: Counter) -> dict:
        pool = stock.copy()
        raw_total, raw_missing = Counter(), Counter()
        crafts = []
        stations = set()
        unresolved = set()

        def need(item, count, stack=()):
            if count <= 0:
                return
            recipe = self.catalog.get(item)
            if recipe is None:
                raw_total[item] += count
            available = min(pool[item], count)
            pool[item] -= available
            remaining = count - available
            if not remaining:
                return
            if item in stack:
                raise ValueError("recipe_dependency_cycle_" + item)
            if recipe is None:
                raw_missing[item] += remaining
                if self.catalog.entries.get(item, {}).get("status") == "unknown_item":
                    unresolved.add(item)
                return
            batches = math.ceil(remaining / recipe["output_count"])
            for ingredient, qty in recipe["ingredients"].items():
                need(ingredient, qty * batches, (*stack, item))
            pool[item] += batches * recipe["output_count"] - remaining
            if recipe.get("requires_crafting_table"):
                stations.add("crafting_table")
            crafts.append({"item": item, "count": batches * recipe["output_count"],
                           "batches": batches, "inputs": recipe["ingredients"],
                           "output_per_batch": recipe["output_count"],
                           "requires_crafting_table": bool(recipe.get("requires_crafting_table"))})

        for item, count in sorted(requirements.items()):
            need(item, count)
        return {"raw_total": raw_total, "raw_missing": raw_missing,
                "crafts": crafts, "stations": stations, "unresolved": unresolved,
                "remaining_stock": pool}

    def refresh(self, observation: dict) -> dict:
        stock = inventory_stock(observation)
        self.catalog.stock = stock.copy()
        self.catalog.visible = Counter(x.get("name") for x in observation.get("visible_blocks") or []
                                       if isinstance(x, dict) and isinstance(x.get("name"), str))
        # Both catalog and ledger are local; only inventory comes from observations.
        requested = self.target_items.copy()
        result = self._compute(stock, requested)
        prerequisites = Counter()
        # Ordinary cobblestone mining requires a wooden pickaxe or better.
        pickaxes = ("wooden_pickaxe", "stone_pickaxe", "iron_pickaxe", "golden_pickaxe",
                    "diamond_pickaxe", "netherite_pickaxe")
        if result["raw_missing"].get("cobblestone") and not any(stock[x] for x in pickaxes):
            prerequisites["wooden_pickaxe"] = 1
        placed_stations = {x.get("name") for x in observation.get("visible_blocks") or []
                           if isinstance(x, dict) and x.get("name") in {"crafting_table", "furnace"}}
        if result["stations"] and "crafting_table" not in placed_stations and not stock["crafting_table"] and not requested["crafting_table"]:
            prerequisites["crafting_table"] = 1
        # The wooden pickaxe prerequisite itself requires a workstation.
        if prerequisites["wooden_pickaxe"] and "crafting_table" not in placed_stations and not stock["crafting_table"] and not requested["crafting_table"]:
            prerequisites["crafting_table"] = 1
        if prerequisites:
            requested.update(prerequisites)
            result = self._compute(stock, requested)
        self.revision += 1
        self.snapshot = {
            "revision": self.revision,
            "minecraft_version": self.catalog.version,
            "targets": dict(self.target_items),
            "build": self.build,
            "prerequisites": dict(prerequisites),
            "inventory": dict(stock),
            "raw_requirements": dict(result["raw_total"]),
            "resource_deficits": dict(result["raw_missing"]),
            "craft_operations": result["crafts"],
            "stations": sorted(result["stations"] | ({"crafting_table"} if prerequisites.get("crafting_table") else set())),
            "observed_stations": sorted(placed_stations),
            "unresolved_items": sorted(result["unresolved"]),
        }
        return self.snapshot

    def suggested_steps(self) -> list[dict]:
        """Recipe-derived action ordering hint, not an instruction to execute.

        Pro still chooses the actual state machine; this deterministic sketch
        prevents missing intermediate crafts and batches material demand.
        """
        s = self.snapshot
        craft_counts = Counter()
        for op in s["craft_operations"]:
            craft_counts[op["item"]] += op["count"]
        emitted, steps = set(), []
        placed = set(s["observed_stations"])

        def place_table():
            if "crafting_table" not in placed:
                produce("crafting_table")
                steps.append({"skill": "place_block", "item": "crafting_table"})
                placed.add("crafting_table")

        def produce(item: str, stack=()):
            if item in emitted:
                return
            if item in stack:
                raise ValueError("suggested_steps_recipe_cycle_" + item)
            recipe = self.catalog.get(item) if craft_counts[item] else None
            if recipe:
                for ingredient in sorted(recipe["ingredients"]):
                    produce(ingredient, (*stack, item))
                if recipe.get("requires_crafting_table"):
                    place_table()
                count = craft_counts[item]
                while count:
                    n = min(count, 32)
                    steps.append({"skill": "craft_item", "item": item, "count": n})
                    count -= n
            elif s["resource_deficits"].get(item):
                steps.append({"skill": "gather_resource", "item": item,
                              "minimum_inventory": s["raw_requirements"][item]})
            emitted.add(item)

        if "crafting_table" in s["stations"] and "crafting_table" not in placed:
            place_table()
        if s["prerequisites"].get("wooden_pickaxe"):
            produce("wooden_pickaxe")
        for item in s["targets"]:
            produce(item)
        if s["build"]:
            steps.append({"skill": s["build"]["skill"], "item": s["build"]["item"]})
        return steps

    def compact(self) -> dict:
        s = self.snapshot
        return {k: s[k] for k in ("revision", "targets", "build", "prerequisites",
                                   "resource_deficits", "observed_stations", "unresolved_items")}


def check_plan_recipe_budget(plan: dict, catalog: RecipeCatalog, observation: dict) -> list[str]:
    """Reject impossible Pro plans before any game-changing action."""
    pool = inventory_stock(observation)
    workstations = {x.get("name") for x in observation.get("visible_blocks") or []
                    if isinstance(x, dict) and x.get("name") == "crafting_table"}
    issues = []
    for state in plan.get("states") or []:
        skill, params = state.get("skill"), state.get("params") or {}
        if skill in {"gather_resource", "hunt_animal", "collect_drop"}:
            check = state.get("success") or {}
            item = check.get("item")
            if check.get("type") == "inventory_at_least" and isinstance(item, str):
                if (set(params.get("types") or []) & {"stone", "cobblestone", "deepslate"} and
                        not any(pool[name] for name in ("wooden_pickaxe", "stone_pickaxe",
                            "iron_pickaxe", "golden_pickaxe", "diamond_pickaxe", "netherite_pickaxe"))):
                    issues.append(state["id"] + ": cannot mine stone without a pickaxe")
                pool[item] = max(pool[item], int(check.get("count") or 0))
        elif skill == "craft_item":
            name, count = params.get("item"), params.get("count", 1)
            if not isinstance(name, str) or type(count) is not int or not 1 <= count <= 32:
                issues.append(state["id"] + ": invalid craft item/count")
                continue
            recipe = catalog.get(name)
            if recipe is None:
                issues.append(state["id"] + ": unknown crafting recipe for " + name)
                continue
            if recipe.get("requires_crafting_table") and "crafting_table" not in workstations:
                issues.append(state["id"] + ": crafting_table not yet placed")
            batches = math.ceil(count / recipe["output_count"])
            for ingredient, quantity in recipe["ingredients"].items():
                required = quantity * batches
                if pool[ingredient] < required:
                    issues.append(state["id"] + f": needs {required} {ingredient}, has {pool[ingredient]}")
                pool[ingredient] = max(0, pool[ingredient] - required)
            pool[name] += batches * recipe["output_count"]
        elif skill == "place_block":
            name = params.get("item")
            if isinstance(name, str) and pool[name] > 0:
                pool[name] -= 1
                if name == "crafting_table":
                    workstations.add(name)
            else:
                issues.append(state["id"] + ": place item not in planned stock")
        if skill in {"craft_item", "place_block"}:
            check = state.get("success") or {}
            item, count = check.get("item"), check.get("count")
            if (check.get("type") == "inventory_at_least" and isinstance(item, str)
                    and type(count) is int and pool[item] < count):
                issues.append(state["id"] + f": success requires {count} {item}, "
                              f"but planned inventory will hold {pool[item]}")
    return issues
