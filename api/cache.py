from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Optional

from dotenv import load_dotenv
import httpx

from SqlAgent.database import DEFAULT_DB_PATH, SCHEMA_CATALOG

load_dotenv()

DEFAULT_DATA_QUERY_TTL_SECONDS = int(os.getenv("REDIS_DATA_QUERY_TTL_SECONDS", "600"))
DEFAULT_SCHEMA_HELP_TTL_SECONDS = int(os.getenv("REDIS_SCHEMA_HELP_TTL_SECONDS", "3600"))
CACHE_KEY_PREFIX = "t2sql:v1"


def get_ttl_for_intent(intent: Optional[str]) -> Optional[int]:
    """Returns the appropriate Redis TTL in seconds for cacheable intents."""
    if intent == "data_query":
        return DEFAULT_DATA_QUERY_TTL_SECONDS
    if intent == "schema_help":
        return DEFAULT_SCHEMA_HELP_TTL_SECONDS
    return None


def _normalize_question(question: str) -> str:
    """Normalizes whitespace and case for consistent cache lookup."""
    return " ".join(question.strip().lower().split())


def _dataset_fingerprint(db_path: Path = DEFAULT_DB_PATH) -> str:
    """Builds a short hash from schema DDL and DuckDB file state to auto-invalidate stale cache."""
    hasher = hashlib.sha256()
    for table_name in sorted(SCHEMA_CATALOG):
        hasher.update(table_name.encode("utf-8"))
        hasher.update(SCHEMA_CATALOG[table_name].encode("utf-8"))
    if db_path.exists():
        stat = db_path.stat()
        hasher.update(f"{stat.st_size}:{int(stat.st_mtime)}".encode("utf-8"))
    return hasher.hexdigest()[:12]


class UpstashRedisCache:
    """Lightweight Upstash Redis REST cache client with per-intent TTL and graceful fallback."""

    def __init__(
        self,
        rest_url: Optional[str] = None,
        rest_token: Optional[str] = None,
        db_path: Path = DEFAULT_DB_PATH,
        timeout: float = 5.0,
    ) -> None:
        self.rest_url = (rest_url or os.getenv("UPSTASH_REDIS_REST_URL") or "").rstrip("/")
        self.rest_token = rest_token or os.getenv("UPSTASH_REDIS_REST_TOKEN") or ""
        self.db_path = db_path
        self._client: Optional[httpx.Client] = (
            httpx.Client(
                base_url=self.rest_url,
                headers={"Authorization": f"Bearer {self.rest_token}"},
                timeout=timeout,
            )
            if self.is_enabled
            else None
        )

    @property
    def is_enabled(self) -> bool:
        """Returns True when both Upstash REST URL and token are configured."""
        return bool(self.rest_url and self.rest_token)

    def close(self) -> None:
        """Closes the underlying HTTP connection pool."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def _command(self, *parts: Any) -> Any:
        """Executes a single Redis command against the Upstash REST API."""
        if self._client is None:
            return None
        response = self._client.post("", json=list(parts))
        response.raise_for_status()
        body = response.json()
        if "error" in body:
            raise RuntimeError(f"Upstash Redis error: {body['error']}")
        return body.get("result")

    def build_key(self, question: str) -> str:
        """Builds a fingerprint-scoped cache key for a standalone question."""
        fingerprint = _dataset_fingerprint(self.db_path)
        q_hash = hashlib.sha256(_normalize_question(question).encode("utf-8")).hexdigest()[:24]
        return f"{CACHE_KEY_PREFIX}:{fingerprint}:{q_hash}"

    def ping(self) -> bool:
        """Returns True when Upstash Redis responds to PING."""
        if not self.is_enabled:
            return False
        try:
            return self._command("PING") == "PONG"
        except Exception:
            return False

    def get(self, question: str) -> Optional[dict[str, Any]]:
        """Fetches a cached response payload for a standalone question if present."""
        if not self.is_enabled:
            return None
        key = self.build_key(question)
        try:
            raw = self._command("GET", key)
            if not raw:
                return None
            payload = json.loads(raw)
            ttl_seconds = int(payload.get("ttl_seconds", 0))
            cached_at = float(payload.get("cached_at_epoch", 0))
            remaining = max(0, int(ttl_seconds - (time.time() - cached_at))) if ttl_seconds else None
            payload["cache_ttl_remaining_seconds"] = remaining
            return payload
        except Exception as exc:
            print(f"[Cache Warning] Redis GET failed ({exc}); bypassing cache.")
            return None

    def set(self, question: str, intent: Optional[str], data: dict[str, Any]) -> Optional[int]:
        """Stores a cacheable response in Upstash Redis with an intent-specific TTL."""
        if not self.is_enabled:
            return None
        ttl_seconds = get_ttl_for_intent(intent)
        if not ttl_seconds or ttl_seconds <= 0:
            return None

        key = self.build_key(question)
        record = {
            **data,
            "cache_ttl_seconds": ttl_seconds,
            "ttl_seconds": ttl_seconds,
            "cached_at_epoch": time.time(),
        }
        try:
            self._command("SET", key, json.dumps(record, ensure_ascii=False), "EX", ttl_seconds)
            return ttl_seconds
        except Exception as exc:
            print(f"[Cache Warning] Redis SET failed ({exc}); continuing without cache.")
            return None

    def clear_all(self) -> int:
        """Deletes all Text-to-SQL cache keys matching CACHE_KEY_PREFIX."""
        if not self.is_enabled:
            return 0
        deleted = 0
        cursor = "0"
        pattern = f"{CACHE_KEY_PREFIX}:*"
        try:
            while True:
                scan_res = self._command("SCAN", cursor, "MATCH", pattern, "COUNT", 100)
                if not isinstance(scan_res, list) or len(scan_res) < 2:
                    break
                cursor = str(scan_res[0])
                keys = scan_res[1] or []
                if keys:
                    deleted += int(self._command("DEL", *keys) or 0)
                if cursor == "0":
                    break
        except Exception as exc:
            print(f"[Cache Warning] Redis clear failed ({exc}).")
        return deleted
