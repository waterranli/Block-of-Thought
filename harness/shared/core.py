"""Shared observation, validation, model routing and verification primitives.

The Minecraft API is the only game interface. This module never uses RCON,
server console commands, hidden world state, or privileged Minecraft data.
"""
from __future__ import annotations

import json
import fcntl
import math
import pathlib
import time
from urllib.parse import urlparse

import requests

from .experiment_support import model_request, model_response, model_error

from .capabilities import EXTRA_TOOLS, GET_TOOLS, validate_extra, verify_extra

BASE = "http://127.0.0.1:18900/api/v1"
DS_URL = "https://api.deepseek.com/chat/completions"
QODER_TEACHER_URL = "http://127.0.0.1:8963/v1/chat/completions"
TEACHER_PROVIDERS = {
    "qoder": (QODER_TEACHER_URL, "qodergateway_api_key"),
    "official": (DS_URL, "deepseek_api_key"),
}
LOG_TYPES = (
    "oak_log", "spruce_log", "birch_log", "jungle_log", "acacia_log",
    "dark_oak_log", "mangrove_log", "cherry_log", "pale_oak_log",
)
RESOURCE_TYPES = list(LOG_TYPES)
UTILITY_TYPES = ["stone", "cobblestone", "crafting_table"]
CRAFT_ITEMS = frozenset(
    ["stick", "crafting_table", "wooden_pickaxe", "stone_pickaxe",
     "furnace", "chest", "wooden_axe", "stone_axe"] +
    [name.removesuffix("_log") + "_planks" for name in LOG_TYPES]
)
TOOLS = frozenset({"/dig", "/move_to", "/craft", "/equip", "done"}) | EXTRA_TOOLS
# These POST endpoints only query state; never retry game-changing actions.
READ_ONLY_ENDPOINTS = frozenset({"/status", "/inventory", "/find_blocks",
                                 "/get_entities", "/events", "/get_block",
                                 "/advancements", "/recipe/lookup"})


class ServiceError(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code + (": " + detail if detail else ""))
        self.code = code


def acquire_scenario_lock(world_root: str | pathlib.Path):
    """Protect one sandbox Bot account from concurrent experiment logins.

    Linux advisory flock is released even if the Python process crashes.
    All experiment clients of this sandbox must opt into the same lock.
    """
    root = pathlib.Path(world_root)
    if not root.is_dir():
        raise ValueError("scenario_world_root_not_found")
    handle = (root / ".experiment.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise ServiceError("scenario_busy") from exc
    return handle


def is_allowed_base(url: str) -> bool:
    parsed = urlparse(url)
    return (parsed.scheme == "https" and bool(parsed.hostname)) or (
        parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "::1")
    )


class Minecraft:
    def __init__(self, base: str = BASE, token: str | None = None):
        if not is_allowed_base(base):
            raise ValueError("Minecraft API must use HTTPS except for loopback")
        self.base = base.rstrip("/")
        self.token = token
        self.owns_login = False
        self.session = requests.Session()
        self.read_retries = []
        self.read_retry_total = 0
        # Stable terrain is reused across turns; falling/fluid facts retain a
        # 3s TTL below, and world writes invalidate their neighborhood.
        self.block_cache_ttl = 15.0
        self._block_cache: dict[tuple[int, int, int], tuple[float, dict]] = {}
        self.block_cache_hits = 0
        self.http_request_count = 0
        self.http_endpoint_counts: dict[str, int] = {}

    def cached_block_name(self, pos):
        """Return a recently observed name, never a guess about missing cells."""
        key = self._extract_block_key({"pos": pos})
        entry = self._block_cache.get(key) if key is not None else None
        if entry is None:
            return None
        stamp, payload = entry
        name = (payload.get("result") or {}).get("name")
        short_lived = name in {"water", "flowing_water", "lava", "flowing_lava",
                               "sand", "red_sand", "gravel", "bubble_column"}
        ttl = min(self.block_cache_ttl, 3.0) if short_lived else self.block_cache_ttl
        if time.monotonic() - stamp > ttl:
            self._block_cache.pop(key, None)
            return None
        return name

    def remember_block_name(self, pos, name):
        """Warm the shared cache from a fresh observation, tagged as name-only.

        A name-only observation must never impersonate a complete /get_block
        response: callers may need authoritative diggable/tool properties.
        """
        key = self._extract_block_key({"pos": pos})
        if key is None or not isinstance(name, str) or not name:
            return
        entry = self._block_cache.get(key)
        if entry is not None and not entry[1].get("_observation_only") and self.cached_block_name(pos):
            return
        if len(self._block_cache) >= 512:
            self._block_cache.clear()
        self._block_cache[key] = (time.monotonic(), {"_observation_only": True,
                                                     "result": {"name": name}})

    @staticmethod
    def _extract_block_key(body: dict | None) -> tuple[int, int, int] | None:
        if not isinstance(body, dict):
            return None
        pos = body.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) == 3:
            try:
                return (math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
            except (TypeError, ValueError):
                return None
        if all(k in body for k in ("x", "y", "z")):
            try:
                return (math.floor(body["x"]), math.floor(body["y"]), math.floor(body["z"]))
            except (TypeError, ValueError):
                return None
        return None

    def invalidate_block_cache(self, pos: tuple[int, int, int] | None = None) -> None:
        sec_blocks = getattr(self, "_agent_v4_section_blocks", None)
        if pos is None:
            self._block_cache.clear()
            if isinstance(sec_blocks, dict):
                sec_blocks.clear()
            return
        bx, by, bz = pos
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    k = (bx + dx, by + dy, bz + dz)
                    self._block_cache.pop(k, None)
                    if isinstance(sec_blocks, dict):
                        sec_blocks.pop(k, None)

    def call(self, path: str, body: dict | None = None, *, method: str = "POST") -> dict:
        self._call_dispatched = False
        cache_key = None
        if path == "/get_block" and getattr(self, "block_cache_ttl", 0) > 0:
            cache_key = self._extract_block_key(body)
            if cache_key is not None:
                entry = self._block_cache.get(cache_key)
                if entry is not None:
                    ts, cached_payload = entry
                    if (not cached_payload.get("_observation_only") and
                            self.cached_block_name(cache_key) is not None):
                        self.block_cache_hits += 1
                        return json.loads(json.dumps(cached_payload))
                    if not cached_payload.get("_observation_only"):
                        self._block_cache.pop(cache_key, None)
        elif path in ("/dig", "/place", "/interact", "/connect", "/disconnect"):
            self.invalidate_block_cache(
                self._extract_block_key(body) if path in ("/dig", "/place", "/interact") else None
            )
        elif path == "/use_item" and isinstance(body, dict):
            # Eating and equipping consumables do not mutate terrain. A targeted
            # world interaction still invalidates the affected neighborhood.
            target = body.get("target")
            target_pos = self._extract_block_key(target) if isinstance(target, dict) else None
            if target_pos is not None:
                self.invalidate_block_cache(target_pos)
            elif body.get("item") in {"water_bucket", "lava_bucket", "bucket",
                                      "bone_meal", "flint_and_steel", "fire_charge"}:
                self.invalidate_block_cache(None)
        checkpoint = getattr(self, "episode_checkpoint", None)
        if checkpoint is not None and path not in READ_ONLY_ENDPOINTS and not path.startswith("/auth/"):
            checkpoint()
        if path.startswith("/") is False or ".." in path:
            raise ValueError("Invalid API path")
        if method not in ("GET", "POST"):
            raise ValueError("Unsupported HTTP method")
        headers = {"Accept": "application/json"}
        if self.token and path != "/auth/login":
            headers["Authorization"] = "Bearer " + self.token
        # One bounded retry is permitted only for state-reading operations.
        # A timeout during /control, /dig, /craft or /move_to remains an
        # unknown outcome and is never repeated without fresh observation.
        attempts = 2 if path in READ_ONLY_ENDPOINTS else 1
        for attempt in range(attempts):
            try:
                self._call_dispatched = True
                timeout = getattr(self, "call_timeout", (6, 65))
                if path == "/dig" and isinstance(timeout, tuple) and len(timeout) == 2:
                    timeout = (timeout[0], min(timeout[1], 35))
                request_started = time.monotonic()
                try:
                    # Count attempted wire requests (including read retries),
                    # independently of logical mc.call() or block-cache hits.
                    self.http_request_count += 1
                    self.http_endpoint_counts[path] = (
                        self.http_endpoint_counts.get(path, 0) + 1)
                    response = self.session.request(
                        method, self.base + path, headers=headers,
                        json=body if method == "POST" else None, timeout=timeout,
                    )
                finally:
                    elapsed = time.monotonic() - request_started
                    if elapsed >= 8:
                        print(json.dumps({"kind": "slow_game_api_request",
                                          "path": path, "attempt": attempt + 1,
                                          "elapsed_s": round(elapsed, 2)}), flush=True)
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ServiceError("non_object_response")
                if not response.ok or payload.get("ok") is not True:
                    error = payload.get("error") or {}
                    exc = ServiceError(str(error.get("code") or "http_" + str(response.status_code)))
                    exc.diagnostics = {k:error[k] for k in ("pos","dist_left","target_unloaded",
                                                            "target_solid","ms","cause") if k in error}
                    if path == "/craft":
                        # A recipe-book rejection can masquerade as missing
                        # ingredients even when all planned inputs exist.
                        # Keep bounded diagnostic fields; never log auth data.
                        for key in ("message", "example_recipe_needs", "inventory", "inner_code"):
                            if key in error:
                                value = error[key]
                                exc.diagnostics[key] = (value[:240] if isinstance(value, str)
                                                        else value)
                    raise exc
                if cache_key is not None and getattr(self, "block_cache_ttl", 0) > 0:
                    if len(self._block_cache) >= 512:
                        self._block_cache.clear()
                    self._block_cache[cache_key] = (time.monotonic(), json.loads(json.dumps(payload)))
                if path == "/status" and isinstance(payload.get("result"), dict):
                    stance = payload["result"].get("pos")
                    if (isinstance(stance, (list, tuple)) and len(stance) == 3
                            and all(type(v) in (int, float) and math.isfinite(v)
                                    for v in stance)):
                        self._agent_v4_last_player_pos = list(stance)
                elif isinstance(payload.get("result"), dict) and payload["result"].get("dimension_changed"):
                    self._block_cache.clear()
                return payload
            except requests.Timeout as exc:
                error = ServiceError("timeout_unknown_outcome", type(exc).__name__)
            except (requests.RequestException, ValueError) as exc:
                error = ServiceError("transport_or_json_error", type(exc).__name__)
            except ServiceError as exc:
                error = exc
            if (attempt + 1 == attempts or
                    error.code not in {"timeout_unknown_outcome",
                                       "transport_or_json_error", "non_object_response"}):
                raise error
            self.read_retry_total += 1
            self.read_retries.append({"path": path, "code": error.code,
                                      "detail": str(error).split(": ", 1)[-1],
                                      "attempt": attempt + 1})
            time.sleep(0.5)
        raise ServiceError("unreachable_read_retry")

    def login_local(self, username: str, password: str):
        result = self.call("/auth/login", {"username": username, "password": password})
        token = result.get("token")
        if not isinstance(token, str) or not token:
            raise ServiceError("no_login_token")
        self.token = token
        self.owns_login = True
        for _ in range(40):
            try:
                state = self.call("/status", method="GET").get("result") or {}
            except ServiceError as exc:
                if exc.code not in ("not_connected", "not_ready", "wrong_server"):
                    raise
                state = {}
            if state.get("ready") is True:
                return
            time.sleep(1)
        raise ServiceError("bot_not_ready")

    def close(self):
        if self.owns_login and self.token:
            try:
                self.call("/auth/logout")
            except ServiceError:
                pass
        self.token = None
        self.session.close()

    def observe(self, *, goal: str, history: list[dict], plan: dict | None = None,
                previous_events_seq: int = 0) -> dict:
        status = self.call("/status", method="GET").get("result") or {}
        status_observed_at = time.monotonic()
        inventory = self.call("/inventory", method="GET").get("result") or {}
        if not status.get("ready") or not status.get("alive"):
            raise ServiceError("not_ready_or_dead")
        if status.get("busy") is not None:
            raise ServiceError("busy")
        # A combined nearest-first query would be saturated by ubiquitous
        # stone and hide rare logs even when trees are visible. Reserve a
        # separate observation quota for the actual task resource.
        resources = self.call("/find_blocks", {
            "types": RESOURCE_TYPES, "radius": 48, "limit": 28
        }).get("result") or {}
        utility_blocks = self.call("/find_blocks", {
            "types": UTILITY_TYPES, "radius": 24, "limit": 12
        }).get("result") or {}
        entities = self.call("/get_entities", {
            "radius": 18, "types": ["hostile", "animal", "item"]
        }).get("result") or {}
        events = self.call("/events", {
            "since": previous_events_seq, "limit": 30
        }).get("result") or {}
        raw_items = inventory.get("items") or []
        items = [
            {"name": x.get("name"), "count": x.get("count"), "slot": x.get("slot"),
             **({"durability_used": x["durability_used"]} if type(x.get("durability_used")) is int else {})}
            for x in raw_items if isinstance(x, dict) and x.get("name")
        ]
        raw_blocks = (resources.get("blocks") or []) + (utility_blocks.get("blocks") or [])
        # Explicit sensory queries from the preceding step expand the Bot's
        # observed world, so dirt, sand, doors, chests, etc. need not be on a
        # static resource list to be actionable.
        for previous in history[-8:]:
            if not previous.get("ok"):
                continue
            measured = previous.get("observed_result") or {}
            if previous.get("tool") == "/get_block":
                query = previous.get("args") or {}
                pos = [query.get("x"), query.get("y"), query.get("z")]
                if _real3(pos) and isinstance(measured.get("name"), str):
                    raw_blocks.append({"name": measured["name"], "pos": pos,
                                       "dist": None})
            elif previous.get("tool") == "/find_blocks":
                raw_blocks.extend(measured.get("blocks") or [])
        visible = [
            {"name": x.get("name"), "pos": x.get("pos"),
             "dist": x.get("dist"), "properties": x.get("properties")}
            for x in raw_blocks
            if isinstance(x, dict) and isinstance(x.get("pos"), list)
        ]
        observations = {
            "goal": goal,
            "player": {k: status.get(k) for k in (
                "pos", "health", "food", "dimension", "time_of_day", "is_day",
                "biome", "alive", "ready", "nearest_hostile", "on_fire",
                "in_water", "submerged", "oxygen", "in_lava", "on_ground",
                "saturation", "effects", "armor_points", "held", "offhand",
                "yaw", "speed", "velocity", "sneaking", "jumping",
                "blocking", "in_vehicle", "raining", "is_sleeping", "thundering",
                "world_time_ticks", "world_age_ticks", "world_day", "daylight_cycle",
                "observation_epoch", "death_count", "respawn_count", "sleep_count", "wake_count",
                "last_death"
            )},
            "inventory": items,
            "equipment": {"armor": inventory.get("armor"),
                          "offhand": inventory.get("offhand"),
                          "held": inventory.get("held")},
            "visible_blocks": visible,
            "nearby_entities": [
                {"id": e.get("id"), "name": e.get("name"), "type": e.get("type"),
                 "item": e.get("item"),
                 "pos": e.get("pos"), "dist": e.get("dist"), "health": e.get("health")}
                for e in (entities.get("entities") or [])[:16] if isinstance(e, dict)
            ],
            "recent_events": (events.get("events") or [])[-8:],
            "recent_actions": history[-5:],
            "plan": plan or {},
            "_last_seq": events.get("last_seq", previous_events_seq),
            "_status_observed_at": status_observed_at,
        }
        return observations


def inventory_count(obs: dict, name: str) -> int:
    return sum(
        int(x.get("count") or 0) for x in obs.get("inventory", [])
        if x.get("name") == name
    )


def log_count(obs: dict) -> int:
    return sum(inventory_count(obs, n) for n in LOG_TYPES)


def task_progress(start: dict, current: dict, task: str) -> int:
    if task in ("collect_logs", "pickup_logs"):
        return log_count(current) - log_count(start)
    if task == "craft_table":
        return (inventory_count(current, "crafting_table") -
                inventory_count(start, "crafting_table"))
    if task == "collect_planks":
        names = [n.removesuffix("_log") + "_planks" for n in LOG_TYPES]
        return sum(inventory_count(current, n) - inventory_count(start, n) for n in names)
    raise ValueError("Unknown task")


def goal_met(start: dict, current: dict, task: str, amount: int) -> bool:
    return task_progress(start, current, task) >= amount


def _real3(pos) -> bool:
    return (isinstance(pos, list) and len(pos) == 3 and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and
                math.isfinite(v) for v in pos))


def normalize_drop_move(obs: dict, decision: dict) -> tuple[dict, str | None]:
    """Normalize only unambiguous actions grounded in an observation.

    mc-agent-api 1.3.21 supports precise entity_id movement (item default
    range=0.5). Prefer the live entity target over stale drop coordinates.
    A two-coordinate move with a missing range can safely use range=2 only
    when the exact x/z target appears in visible_blocks.
    """
    if not isinstance(decision, dict) or decision.get("tool") != "/move_to":
        return decision, None
    args = decision.get("args") or {}
    if not isinstance(args, dict):
        return decision, None
    # Never silently remove unsupported keys while normalizing an LLM action:
    # policy validation must still reject the original unsafe payload.
    if (("entity_id" in args and
         set(args) - {"entity_id", "range", "timeout", "allow_partial"}) or
            ("entity_id" not in args and
             set(args) - {"x", "y", "z", "range", "timeout", "allow_partial"})):
        return decision, None
    if set(args) == {"x", "z"} and all(
            isinstance(args[k], (int, float)) and not isinstance(args[k], bool)
            for k in ("x", "z")):
        if any(_real3(block.get("pos")) and
               block["pos"][0] == args["x"] and
               block["pos"][2] == args["z"]
               for block in obs.get("visible_blocks", [])):
            return ({**decision, "args": {**args, "range": 2}},
                    "observed_block_move_default_range_2")
    drops = [
        e for e in obs.get("nearby_entities", [])
        if e.get("name") == "item" and _real3(e.get("pos"))
    ]
    drop = None
    if "entity_id" in args:
        drop = next((e for e in drops if e.get("id") == args["entity_id"]), None)
    elif "x" in args and "z" in args:
        drop = next((e for e in drops if e["pos"][0] == args["x"] and
                     e["pos"][2] == args["z"]), None)
    if drop is None:
        return decision, None
    extra = {k: args[k] for k in ("timeout", "allow_partial") if k in args}
    normalized = {
        **decision,
        "args": {"entity_id": drop["id"], "range": 0.5, **extra}
    }
    if normalized["args"] == args:
        return decision, None
    return normalized, "observed_item_entity_precise_range"


def validate(obs: dict, decision: dict) -> str | None:
    if not isinstance(decision, dict):
        return "decision_not_object"
    action = decision.get("tool")
    args = decision.get("args")
    if action not in TOOLS or not isinstance(args, dict):
        return "unknown_tool_or_args"
    visible = obs.get("visible_blocks") or []
    if action == "done":
        return None if args == {} else "done_args_not_empty"
    if action == "/dig":
        pos = args.get("pos")
        if not _real3(pos) or args.get("collect") is not True:
            return "invalid_dig_args"
        if not any(x.get("pos") == pos for x in visible):
            return "unobserved_dig_target"
        if set(args) != {"pos", "collect"}:
            return "unexpected_dig_keys"
    elif action == "/move_to":
        opt = {"timeout", "allow_partial"}
        keys = set(args) - opt
        if (set(args) - opt - {"entity_id", "x", "y", "z", "range"} or
                ("timeout" in args and
                 (type(args["timeout"]) is not int or
                  not 1000 <= args["timeout"] <= 20000)) or
                ("allow_partial" in args and type(args["allow_partial"]) is not bool)):
            return "invalid_move_options"
        if keys == {"x", "y", "z", "range"}:
            if args["range"] != 0 or not _real3([args["x"], args["y"], args["z"]]):
                return "invalid_exact_item_move"
            if not any(e.get("name") == "item" and e.get("pos") == [
                       args["x"], args["y"], args["z"]]
                       for e in obs.get("nearby_entities", [])):
                return "unobserved_exact_item_move"
        elif keys in ({"entity_id", "range"}, {"entity_id"}):
            if (type(args["entity_id"]) is not int or
                    type(args.get("range", 0.5)) not in (int, float) or
                    not 0 <= args.get("range", 0.5) <= 2):
                return "invalid_move_entity"
            if not any(e.get("id") == args["entity_id"] and e.get("name") == "item"
                       and isinstance(e.get("item"), str)
                       for e in obs.get("nearby_entities", [])):
                return "unobserved_item_target"
        elif keys == {"x", "z", "range"}:
            if not (all(isinstance(args.get(k), (int, float)) and
                        not isinstance(args.get(k), bool) for k in ("x", "z"))
                    and args.get("range") in (1, 2)):
                return "invalid_move_args"
            block_target = any(x["pos"][0] == args["x"] and x["pos"][2] == args["z"]
                               for x in visible if _real3(x.get("pos")))
            drop_target = any(e["pos"][0] == args["x"] and e["pos"][2] == args["z"]
                              for e in obs.get("nearby_entities", [])
                              if e.get("name") == "item" and _real3(e.get("pos")))
            close_local_step = (_real3(obs.get("player", {}).get("pos")) and
                                math.hypot(args["x"] - obs["player"]["pos"][0],
                                           args["z"] - obs["player"]["pos"][2]) <= 8)
            if not (block_target or drop_target or close_local_step):
                return "unobserved_move_target"
        else:
            return "invalid_move_keys"
    elif action == "/craft":
        from .capabilities import _item
        if set(args) != {"item", "count"} or not _item(args.get("item")):
            return "unsafe_craft"
        if type(args.get("count")) is not int or not 1 <= args["count"] <= 32:
            return "invalid_craft_count"
    elif action == "/equip":
        if set(args) != {"item", "slot"} or args.get("slot") not in (
                "hand", "off-hand", "head", "torso", "legs", "feet"):
            return "invalid_equip"
        if not isinstance(args.get("item"), str) or inventory_count(obs, args["item"]) < 1:
            return "missing_equip_item"
    else:
        return validate_extra(obs, action, args)
    return None


def verified_action(before: dict, after: dict, decision: dict, result: dict) -> tuple[bool, str]:
    action, args = decision["tool"], decision["args"]
    if action == "/dig":
        name = next((x.get("name") for x in before["visible_blocks"]
                     if x.get("pos") == args["pos"]), None)
        if result.get("dug") == name:
            return True, "server_confirmed_dig"
        if name and inventory_count(after, name) > inventory_count(before, name):
            return True, "inventory_increase"
        return False, "dig_unverified"
    if action == "/craft":
        delta = inventory_count(after, args["item"]) - inventory_count(before, args["item"])
        return (delta >= args["count"], "craft_delta=" + str(delta))
    if action == "/move_to":
        if result.get("partial") is True:
            return False, "partial_path_not_goal_reached"
        pos = after["player"]["pos"]
        if not _real3(pos):
            return False, "missing_post_position"
        target_drop = None
        if "y" in args:
            target_drop = next((e for e in before.get("nearby_entities", [])
                                if e.get("name") == "item" and e.get("pos") ==
                                [args["x"], args["y"], args["z"]]), None)
        if target_drop is not None:
            increase = log_count(after) - log_count(before)
            return (increase > 0, "pickup_log_delta=" + str(increase))
        if "entity_id" in args:
            entity = next((e for e in before.get("nearby_entities", [])
                           if e.get("id") == args["entity_id"]), None)
            if not entity or not _real3(entity.get("pos")):
                return False, "missing_item_position"
            target = entity["pos"]
            if entity.get("name") == "item":
                item_text = entity.get("item") or ""
                if isinstance(item_text, str):
                    parts = item_text.rsplit("x", 1)
                    item_name = parts[0] if len(parts) == 2 and parts[1].isdigit() else item_text
                else:
                    item_name = ""
                if item_name and item_name.isascii() and item_name.replace("_", "").isalnum():
                    gained = inventory_count(after, item_name) - inventory_count(before, item_name)
                else:
                    gained = sum(int(x.get("count") or 0) for x in after.get("inventory", [])) - sum(
                        int(x.get("count") or 0) for x in before.get("inventory", []))
                return gained > 0, "pickup_inventory_delta=" + str(gained)
            dist = math.hypot(pos[0] - target[0], pos[2] - target[2])
        else:
            dist = math.hypot(pos[0] - args["x"], pos[2] - args["z"])
        return (dist <= args["range"] + 1.5, "target_distance=" + str(round(dist, 2)))
    if action == "/equip":
        if args["slot"] == "hand":
            held = after["player"].get("held") or {}
            return (held.get("name") == args["item"], "held_item_checked")
        equipment = after.get("equipment") or {}
        if args["slot"] == "off-hand":
            return ((equipment.get("offhand") or {}).get("name") == args["item"],
                    "offhand_item_checked")
        slot_name = "chest" if args["slot"] == "torso" else args["slot"]
        return (((equipment.get("armor") or {}).get(slot_name) or {}).get("name")
                == args["item"], "armor_slot_checked")
    return verify_extra(before, after, action, args, result)



class DeepSeek:
    def __init__(self, key: str, *, url: str = QODER_TEACHER_URL,
                 timeout: int = 75):
        if not is_allowed_base(url):
            raise ValueError("Teacher API must use HTTPS except for loopback")
        self.key = key
        self.url = url
        self.session = requests.Session()
        self.timeout = timeout

    def ask(self, model: str, system: str, observation: dict,
            *, max_tokens: int = 500, thinking: bool = False,
            messages: list[dict] | None = None) -> tuple[dict, dict]:
        payload = {
            "model": model,
            "messages": messages if messages is not None else [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(
                    {k: v for k, v in observation.items() if not k.startswith("_")},
                    ensure_ascii=False, separators=(",", ":"))},
            ],
            "response_format": {"type": "json_object"},
            "thinking": {"type": "enabled" if thinking else "disabled"},
            "max_tokens": max_tokens,
            "stream": False,
        }
        call_id = model_request(payload, self.url, self.timeout)
        try:
            response = self.session.post(self.url, json=payload, headers={
                "Authorization": "Bearer " + self.key,
                "Content-Type": "application/json",
            }, timeout=(6, self.timeout))
            model_response(call_id, response)
            if response.status_code != 200:
                raise ServiceError("teacher_http_" + str(response.status_code))
            data = response.json()
            answer = data["choices"][0]
            if answer.get("finish_reason") == "length":
                raise ServiceError("teacher_output_truncated")
            content = answer["message"].get("content")
            if not isinstance(content, str) or not content.strip():
                raise ServiceError("teacher_empty_response")
            obj = json.loads(content)
            if not isinstance(obj, dict):
                raise ServiceError("teacher_not_object")
            usage = dict(data.get("usage") or {})
            # OpenAI-compatible gateways may put cache counts inside
            # prompt_tokens_details rather than DeepSeek's top-level fields.
            details = usage.get("prompt_tokens_details")
            if ("prompt_cache_hit_tokens" not in usage and
                    isinstance(details, dict) and
                    type(details.get("cached_tokens")) is int):
                hits = details["cached_tokens"]
                prompt_tokens = usage.get("prompt_tokens") or 0
                if type(prompt_tokens) is int and 0 <= hits <= prompt_tokens:
                    usage["prompt_cache_hit_tokens"] = hits
                    usage.setdefault("prompt_cache_miss_tokens", prompt_tokens - hits)
            return obj, usage
        except requests.RequestException as exc:
            model_error(call_id, "teacher_transport_error")
            raise ServiceError("teacher_transport_error") from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            model_error(call_id, "teacher_invalid_json")
            raise ServiceError("teacher_invalid_json") from exc

    def close(self):
        self.session.close()


def open_teacher(model_root: pathlib.Path, *, provider: str = "qoder",
                 timeout: int = 75) -> DeepSeek:
    """Open the selected teacher channel; no automatic paid API fallback."""
    if provider not in TEACHER_PROVIDERS:
        raise ValueError("Unknown teacher provider: " + provider)
    url, filename = TEACHER_PROVIDERS[provider]
    try:
        key = (model_root / ".secrets" / filename).read_text().strip()
    except OSError as exc:
        raise ServiceError("missing_teacher_key", provider) from exc
    if not key:
        raise ServiceError("missing_teacher_key", provider)
    return DeepSeek(key, url=url, timeout=timeout)


def write_jsonl(stream, row: dict):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    stream.flush()
