from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request payload for executing a Text-to-SQL question."""

    question: str = Field(..., min_length=1, description="Natural-language analytics or schema question.")
    thread_id: Optional[str] = Field(
        default=None,
        description="Conversation session ID. Reuse the same thread_id for follow-up questions.",
    )
    user_id: Optional[str] = Field(default=None, description="Optional user identifier for Langfuse tracing.")
    use_cache: bool = Field(
        default=True,
        description="Use Upstash Redis cache for standalone queries (always bypassed for follow-up memory turns).",
    )


class QueryResponse(BaseModel):
    """Response payload returned by POST /query."""

    thread_id: str
    question: str
    intent: Optional[str] = None
    validated_sql: Optional[str] = None
    query_result: Optional[list[dict[str, Any]]] = None
    final_answer: str
    cache_hit: bool = False
    cache_bypass_reason: Optional[str] = None
    cache_ttl_seconds: Optional[int] = None
    cache_ttl_remaining_seconds: Optional[int] = None
    used_memory: bool = False
    memory_turn_count: int = 0
    guard_passed: Optional[bool] = None
    retry_count: int = 0
    fallback_used: bool = False
    models_used: list[str] = Field(default_factory=list)
    latency_seconds: float = 0.0


class SessionMemoryResponse(BaseModel):
    """Current sliding-window conversation memory for a thread_id."""

    thread_id: str
    window_size: int
    turn_count: int
    recent_turns: list[dict[str, Any]]


class HealthResponse(BaseModel):
    """Service health and integration status."""

    status: str
    duckdb_ready: bool
    tables: list[str]
    langfuse_enabled: bool
    redis_cache_enabled: bool
    redis_cache_healthy: bool


class CacheClearResponse(BaseModel):
    """Result of clearing Redis cache keys."""

    redis_cache_enabled: bool
    cleared_keys: int
