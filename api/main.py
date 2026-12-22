from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import sys
import time
from typing import Any, Optional
import uuid

from fastapi import FastAPI, HTTPException

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from SqlAgent.agent import (
    MEMORY_WINDOW_SIZE,
    build_text_to_sql_graph,
    clear_session_memory,
    get_session_turns,
    invoke_with_metrics,
    sync_turn_to_memory,
)
from SqlAgent.database import SCHEMA_CATALOG, get_connection
from SqlAgent.observability import is_langfuse_enabled
from api.cache import UpstashRedisCache, get_ttl_for_intent
from api.schemas import (
    CacheClearResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SessionMemoryResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes the LangGraph agent and Upstash Redis cache client for the API lifecycle."""
    app.state.agent_graph = build_text_to_sql_graph()
    app.state.redis_cache = UpstashRedisCache()
    try:
        yield
    finally:
        app.state.redis_cache.close()


app = FastAPI(
    title="Enterprise E-Commerce Text-to-SQL API",
    description="FastAPI backend for the LangGraph Text-to-SQL agent with Upstash Redis caching and session memory.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_agent(request_app: FastAPI) -> Any:
    return request_app.state.agent_graph


def _get_cache(request_app: FastAPI) -> UpstashRedisCache:
    return request_app.state.redis_cache


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Checks DuckDB, Langfuse, and Upstash Redis availability."""
    duckdb_ready = False
    tables: list[str] = []
    try:
        with get_connection(read_only=True) as conn:
            tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
            duckdb_ready = set(SCHEMA_CATALOG.keys()).issubset(set(tables))
    except Exception:
        duckdb_ready = False

    cache = _get_cache(app)
    return HealthResponse(
        status="ok" if duckdb_ready else "degraded",
        duckdb_ready=duckdb_ready,
        tables=tables,
        langfuse_enabled=is_langfuse_enabled(),
        redis_cache_enabled=cache.is_enabled,
        redis_cache_healthy=cache.ping() if cache.is_enabled else False,
    )


@app.post("/query", response_model=QueryResponse)
def query_agent(payload: QueryRequest) -> QueryResponse:
    """Executes a user question, using Upstash Redis only for standalone turns and LangGraph memory for follow-ups."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    thread_id = payload.thread_id or str(uuid.uuid4())
    agent_graph = _get_agent(app)
    cache = _get_cache(app)

    existing_turns = get_session_turns(agent_graph, thread_id)
    has_active_memory = len(existing_turns) > 0

    # Never serve follow-up turns from cache so conversation memory always handles context.
    cache_bypass_reason: Optional[str] = None
    if not payload.use_cache:
        cache_bypass_reason = "disabled_by_caller"
    elif has_active_memory:
        cache_bypass_reason = "active_session_memory"

    if payload.use_cache and not has_active_memory:
        started = time.perf_counter()
        cached = cache.get(question)
        if cached is not None:
            updated_turns = sync_turn_to_memory(
                app=agent_graph,
                thread_id=thread_id,
                question=question,
                intent=cached.get("intent"),
                validated_sql=cached.get("validated_sql"),
                final_answer=cached.get("final_answer"),
            )
            elapsed = round(time.perf_counter() - started, 4)
            return QueryResponse(
                thread_id=thread_id,
                question=question,
                intent=cached.get("intent"),
                validated_sql=cached.get("validated_sql"),
                query_result=cached.get("query_result"),
                final_answer=cached.get("final_answer") or "",
                cache_hit=True,
                cache_bypass_reason=None,
                cache_ttl_seconds=cached.get("cache_ttl_seconds"),
                cache_ttl_remaining_seconds=cached.get("cache_ttl_remaining_seconds"),
                used_memory=False,
                memory_turn_count=len(updated_turns),
                guard_passed=cached.get("guard_passed"),
                retry_count=0,
                fallback_used=False,
                models_used=[],
                latency_seconds=elapsed,
            )

    try:
        result, metrics = invoke_with_metrics(
            app=agent_graph,
            question=question,
            thread_id=thread_id,
            user_id=payload.user_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc

    intent = result.get("intent")
    cache_ttl_seconds: Optional[int] = None
    can_cache = (
        payload.use_cache
        and not has_active_memory
        and not result.get("security_blocked")
        and not result.get("error_message")
        and get_ttl_for_intent(intent) is not None
    )
    if can_cache:
        cache_ttl_seconds = cache.set(
            question=question,
            intent=intent,
            data={
                "intent": intent,
                "validated_sql": result.get("validated_sql"),
                "query_result": result.get("query_result"),
                "final_answer": result.get("final_answer") or "",
                "guard_passed": metrics.get("guard_passed"),
            },
        )
    elif cache_bypass_reason is None:
        if result.get("security_blocked") or result.get("error_message"):
            cache_bypass_reason = "not_cacheable_error_or_blocked"
        elif get_ttl_for_intent(intent) is None:
            cache_bypass_reason = "not_cacheable_intent"

    updated_turns = get_session_turns(agent_graph, thread_id)
    return QueryResponse(
        thread_id=thread_id,
        question=question,
        intent=intent,
        validated_sql=result.get("validated_sql"),
        query_result=result.get("query_result"),
        final_answer=result.get("final_answer") or "",
        cache_hit=False,
        cache_bypass_reason=cache_bypass_reason,
        cache_ttl_seconds=cache_ttl_seconds,
        cache_ttl_remaining_seconds=cache_ttl_seconds,
        used_memory=has_active_memory,
        memory_turn_count=len(updated_turns),
        guard_passed=metrics.get("guard_passed"),
        retry_count=metrics.get("retry_count", 0),
        fallback_used=metrics.get("fallback_used", False),
        models_used=metrics.get("models_used", []),
        latency_seconds=metrics.get("latency_seconds", 0.0),
    )


@app.get("/sessions/{thread_id}/memory", response_model=SessionMemoryResponse)
def get_session_memory(thread_id: str) -> SessionMemoryResponse:
    """Inspects the active 6-turn sliding-window memory for a session."""
    turns = get_session_turns(_get_agent(app), thread_id)
    return SessionMemoryResponse(
        thread_id=thread_id,
        window_size=MEMORY_WINDOW_SIZE,
        turn_count=len(turns),
        recent_turns=turns,
    )


@app.delete("/sessions/{thread_id}")
def reset_session_memory(thread_id: str) -> dict[str, str]:
    """Clears conversation memory for a session."""
    clear_session_memory(_get_agent(app), thread_id)
    return {"status": "cleared", "thread_id": thread_id}


@app.delete("/cache", response_model=CacheClearResponse)
def clear_redis_cache() -> CacheClearResponse:
    """Clears all Text-to-SQL cached entries from Upstash Redis."""
    cache = _get_cache(app)
    cleared = cache.clear_all()
    return CacheClearResponse(
        redis_cache_enabled=cache.is_enabled,
        cleared_keys=cleared,
    )
