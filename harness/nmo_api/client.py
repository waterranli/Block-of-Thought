"""Minecraft Agent REST API v1.3 (v1.3.1 vehicle extension).

Based on user-supplied 'Minecraft Agent API 规范 v1.3' dated 2026-11-03.
This module is synchronous, stdlib typing + requests. No calls occur at import.

Safety: allow_actions=False by default. window/view is treated as an action
because it opens an inventory window and may require interaction/pathfinding.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import requests

DEFAULT_BASE_URL = os.environ.get("NMO_API_BASE_URL", "https://apiin.nmo.net.cn/api/v1")

READ_GET = frozenset({"status", "inventory", "events"})
READ_POST = frozenset({"events", "find_blocks", "get_block", "get_entities", "advancements"})
ACT_POST = frozenset({
    "connect", "disconnect", "move_to", "dig", "place", "interact", "use_item",
    "attack", "shoot", "craft", "window/view", "window/act", "equip",
    "posture", "dismount", "drop", "chat", "stop",
})
# The API allows concurrently calling posture, stop, and observation methods.
# All other gameplay operations are serialized within this client instance.
NON_LOCKING_POST = frozenset({"posture", "stop", "connect", "disconnect"})


@dataclass
class APIError(Exception):
    code: str
    message: str = ""
    http_status: int = 0
    context: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.code} [HTTP {self.http_status}]: {self.message}"


class MinecraftAPI:
    """Safe read-only-by-default client for the contest API."""

    def __init__(
        self, *,
        base_url: str = DEFAULT_BASE_URL,
        token: Optional[str] = None,
        session: Optional[requests.Session] = None,
        allow_actions: bool = False,
        timeout: tuple[float, float] = (8.0, 120.0),
    ):
        if not base_url.startswith("https://"):
            raise ValueError("Base URL must use HTTPS (credentials are Bearer tokens).")
        self.base_url = base_url.rstrip("/")
        self.token = token if token is not None else os.environ.get("MC_API_TOKEN")
        self.session = session or requests.Session()
        self.allow_actions = bool(allow_actions)
        self.timeout = timeout
        self._action_lock = threading.Lock()

    def _request(self, method: str, path: str, *,
                 data: Optional[Mapping[str, Any]] = None,
                 params: Optional[Mapping[str, Any]] = None,
                 auth_required: bool = True) -> dict[str, Any]:
        if method == "GET" and path not in READ_GET:
            raise ValueError(f"Unsupported GET endpoint: {path}")
        if method == "POST" and path not in READ_POST | ACT_POST | {"auth/login", "auth/logout"}:
            raise ValueError(f"Unsupported POST endpoint: {path}")
        if auth_required and not self.token:
            raise APIError("missing_token", "Supply MC_API_TOKEN or a private token file; no game request was sent.")
        headers = {"Accept": "application/json"}
        if self.token and auth_required:
            headers["Authorization"] = f"Bearer {self.token}"
        kwargs: dict[str, Any] = {"headers": headers, "timeout": self.timeout}
        if params is not None:
            kwargs["params"] = dict(params)
        if method == "POST":
            kwargs["json"] = dict(data) if data is not None else {}
        try:
            response = self.session.request(method, f"{self.base_url}/{path}", **kwargs)
        except requests.RequestException as exc:
            raise APIError("transport_error", str(exc)) from exc
        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise APIError("invalid_response", "Expected JSON response", response.status_code) from exc
        if not isinstance(payload, dict):
            raise APIError("invalid_response", "Expected JSON object", response.status_code)
        error = payload.get("error")
        err = error if isinstance(error, dict) else {}
        if not response.ok or payload.get("ok") is not True:
            code = str(err.get("code") or ("http_" + str(response.status_code) if not response.ok else "business_error"))
            message = str(err.get("message") or response.reason or "API rejected request")
            raise APIError(code, message, response.status_code,
                           {k: v for k, v in err.items() if k not in ("code", "message")})
        return payload

    @staticmethod
    def _result(payload: dict[str, Any]) -> dict[str, Any]:
        # Most v1.3 endpoints use {ok,ms,result}; auth/login and /auth/logout
        # are exceptions in the published examples.
        result = payload.get("result")
        if isinstance(result, dict):
            return result
        if "result" in payload:
            raise APIError("invalid_response", "Expected result object")
        if payload.get("ok") is True:
            return {k: v for k, v in payload.items() if k not in ("ok", "ms")}
        raise APIError("invalid_response", "Missing result")

    @staticmethod
    def _coord(pos: list[float] | tuple[float, float, float]) -> list[float]:
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise ValueError("pos must be [x, y, z]")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pos):
            raise ValueError("pos entries must be numbers, not booleans or strings")
        return list(pos)

    def login(self, username: str, password: str) -> dict[str, Any]:
        """Explicit call only; successful login connects bot and invalidates prior token."""
        if not username or not password:
            raise ValueError("username and password are required")
        payload = self._request("POST", "auth/login",
                                data={"username": username, "password": password}, auth_required=False)
        result = self._result(payload)
        token = payload.get("token") or result.get("token")
        if not isinstance(token, str) or not token:
            raise APIError("invalid_response", "Login succeeded without a token")
        self.token = token
        # Never return the token as part of the display-friendly summary.
        return {k: v for k, v in result.items() if k != "token"}

    def logout(self) -> dict[str, Any]:
        self._require_actions("auth/logout")
        result = self._result(self._request("POST", "auth/logout"))
        self.token = None
        return result

    def _require_actions(self, path: str) -> None:
        if not self.allow_actions:
            raise APIError("actions_disabled", f"{path} requires allow_actions=True; no request was sent")

    def get(self, path: str, *, params: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        return self._result(self._request("GET", path, params=params))

    def post(self, path: str, body: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        if path in READ_POST:
            return self._result(self._request("POST", path, data=body))
        if path not in ACT_POST:
            raise ValueError(f"Not an allowed operation: {path}")
        self._require_actions(path)
        if path in NON_LOCKING_POST:
            return self._result(self._request("POST", path, data=body))
        with self._action_lock:
            # Check the server state before changing the world, but note there can
            # still be remote competing clients. Server 'busy' remains authoritative.
            state = self.status()
            if not state.get("ready", False):
                raise APIError("not_ready", "Bot not confirmed alive in competition server")
            if state.get("busy") is not None:
                raise APIError("busy", f"Server already executing: {state['busy']}")
            return self._result(self._request("POST", path, data=body))

    def status(self) -> dict[str, Any]:
        return self.get("status")

    def inventory(self) -> dict[str, Any]:
        return self.get("inventory")

    def events(self, since: int = 0, limit: int = 50) -> dict[str, Any]:
        if not isinstance(since, int) or isinstance(since, bool) or since < 0:
            raise ValueError("since must be a nonnegative integer")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500:
            raise ValueError("limit must be in 1..500")
        return self.get("events", params={"since": since, "limit": limit})

    def advancements(self, status: str = "completed", include_recipes: bool = False) -> dict[str, Any]:
        if not isinstance(status, str) or not status:
            raise ValueError("advancements status must be a non-empty string; only completed is documented")
        return self.post("advancements", {"status": status, "include_recipes": include_recipes})

    def find_blocks(self, types: Optional[list[str]] = None, radius: int = 16, limit: int = 20,
                    properties: Optional[dict] = None, mature: Optional[bool] = None) -> dict[str, Any]:
        if not 1 <= radius <= 64:
            raise ValueError("radius must be between 1 and 64")
        body: dict[str, Any] = {"radius": radius, "limit": limit}
        if types is not None:
            body["types"] = types
        if properties is not None:
            body["properties"] = properties
        if mature is not None:
            body["mature"] = mature
        return self.post("find_blocks", body)

    def get_block(self, pos: list[float] | tuple[float, float, float]) -> dict[str, Any]:
        return self.post("get_block", {"pos": self._coord(pos)})

    def get_entities(self, radius: int = 24, types: Optional[list[str]] = None) -> dict[str, Any]:
        body: dict[str, Any] = {"radius": radius}
        if types:
            body["types"] = types
        return self.post("get_entities", body)

    def action(self, path: str, body: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        """Explicit, protected mutation/action. See the contest spec for each body."""
        return self.post(path, body)
