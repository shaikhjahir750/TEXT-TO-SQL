from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Iterator, Optional
import uuid

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from SqlAgent.agent import (
    MAX_RETRIES,
    MEMORY_WINDOW_SIZE,
    _RUN_METRICS,
    _determine_guard_passed,
    build_text_to_sql_graph,
    clear_session_memory,
    get_session_turns,
    invoke_with_metrics,
    sync_turn_to_memory,
)
from SqlAgent.database import SCHEMA_CATALOG, get_connection
from SqlAgent.observability import is_langfuse_enabled, trace_agent_run
from api.cache import UpstashRedisCache, get_ttl_for_intent
from api.dashboard import get_dashboard_data
from api.schemas import (
    CacheClearResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SessionMemoryResponse,
)
from api.telemetry import TelemetryManager

FRONTEND_DIR = PROJECT_ROOT / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes the LangGraph agent, Upstash Redis cache, and telemetry manager."""
    app.state.agent_graph = build_text_to_sql_graph()
    app.state.redis_cache = UpstashRedisCache()
    app.state.telemetry = TelemetryManager()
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


def _get_telemetry(request_app: FastAPI) -> TelemetryManager:
    return request_app.state.telemetry


def _sse_event(event: str, data: Any) -> str:
    """Formats a Server-Sent Events frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _compute_cache_bypass_reason(use_cache: bool, has_active_memory: bool) -> Optional[str]:
    if not use_cache:
        return "disabled_by_caller"
    if has_active_memory:
        return "active_session_memory"
    return None


def _try_cache_hit(
    *,
    cache: UpstashRedisCache,
    agent_graph: Any,
    question: str,
    thread_id: str,
    use_cache: bool,
    has_active_memory: bool,
) -> Optional[QueryResponse]:
    """Checks Upstash Redis for standalone turns and syncs hits into MemorySaver."""
    if not (use_cache and not has_active_memory):
        return None
    started = time.perf_counter()
    cached = cache.get(question)
    if cached is None:
        return None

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


def _maybe_store_cache(
    *,
    cache: UpstashRedisCache,
    question: str,
    result: dict[str, Any],
    metrics: dict[str, Any],
    use_cache: bool,
    has_active_memory: bool,
    current_bypass_reason: Optional[str],
) -> tuple[Optional[int], Optional[str]]:
    """Stores standalone successful responses in Redis with an intent-based TTL."""
    intent = result.get("intent")
    can_cache = (
        use_cache
        and not has_active_memory
        and not result.get("security_blocked")
        and not result.get("error_message")
        and get_ttl_for_intent(intent) is not None
    )
    if can_cache:
        ttl = cache.set(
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
        return ttl, current_bypass_reason

    if current_bypass_reason is not None:
        return None, current_bypass_reason
    if result.get("security_blocked") or result.get("error_message"):
        return None, "not_cacheable_error_or_blocked"
    if get_ttl_for_intent(intent) is None:
        return None, "not_cacheable_intent"
    return None, None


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
    telemetry = _get_telemetry(app)

    allowed, quota = telemetry.check_quota()
    if not allowed:
        msg = f"Daily API call limit reached ({quota['daily_calls_used']}/{quota['daily_limit']})."
        telemetry.record_event(
            endpoint="/query",
            thread_id=thread_id,
            question=question,
            status_code=429,
            error=msg,
        )
        raise HTTPException(status_code=429, detail=msg)

    existing_turns = get_session_turns(agent_graph, thread_id)
    has_active_memory = len(existing_turns) > 0
    cache_bypass_reason = _compute_cache_bypass_reason(payload.use_cache, has_active_memory)

    cached_response = _try_cache_hit(
        cache=cache,
        agent_graph=agent_graph,
        question=question,
        thread_id=thread_id,
        use_cache=payload.use_cache,
        has_active_memory=has_active_memory,
    )
    if cached_response is not None:
        telemetry.record_event(
            endpoint="/query",
            thread_id=thread_id,
            question=question,
            intent=cached_response.intent,
            cache_hit=True,
            models_used=[],
            fallback_used=False,
            retry_count=0,
            guard_passed=cached_response.guard_passed,
            latency_seconds=cached_response.latency_seconds,
            status_code=200,
        )
        return cached_response

    try:
        result, metrics = invoke_with_metrics(
            app=agent_graph,
            question=question,
            thread_id=thread_id,
            user_id=payload.user_id,
        )
    except Exception as exc:
        telemetry.record_event(
            endpoint="/query",
            thread_id=thread_id,
            question=question,
            status_code=500,
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc

    cache_ttl_seconds, cache_bypass_reason = _maybe_store_cache(
        cache=cache,
        question=question,
        result=result,
        metrics=metrics,
        use_cache=payload.use_cache,
        has_active_memory=has_active_memory,
        current_bypass_reason=cache_bypass_reason,
    )

    updated_turns = get_session_turns(agent_graph, thread_id)
    response = QueryResponse(
        thread_id=thread_id,
        question=question,
        intent=result.get("intent"),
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

    telemetry.record_event(
        endpoint="/query",
        thread_id=thread_id,
        question=question,
        intent=response.intent,
        cache_hit=False,
        models_used=response.models_used,
        fallback_used=response.fallback_used,
        retry_count=response.retry_count,
        guard_passed=response.guard_passed,
        security_blocked=bool(result.get("security_blocked")),
        latency_seconds=response.latency_seconds,
        status_code=200,
        error=result.get("error_message"),
    )
    return response


@app.post("/query/stream")
def stream_query_agent(payload: QueryRequest) -> StreamingResponse:
    """Streams live LangGraph node updates, SQL, table rows, and answer text via SSE."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    thread_id = payload.thread_id or str(uuid.uuid4())
    agent_graph = _get_agent(app)
    cache = _get_cache(app)
    telemetry = _get_telemetry(app)

    def event_generator() -> Iterator[str]:
        allowed, quota = telemetry.check_quota()
        if not allowed:
            msg = (
                f"Daily API limit reached ({quota['daily_calls_used']}/{quota['daily_limit']} calls). "
                "Further queries are restricted until the daily counter resets."
            )
            telemetry.record_event(
                endpoint="/query/stream",
                thread_id=thread_id,
                question=question,
                status_code=429,
                error=msg,
            )
            yield _sse_event("error", {"code": "daily_limit_exceeded", "message": msg, "quota": quota})
            return

        existing_turns = get_session_turns(agent_graph, thread_id)
        has_active_memory = len(existing_turns) > 0
        cache_bypass_reason = _compute_cache_bypass_reason(payload.use_cache, has_active_memory)

        yield _sse_event("start", {
            "thread_id": thread_id,
            "used_memory": has_active_memory,
            "memory_turn_count": len(existing_turns),
        })

        cached_response = _try_cache_hit(
            cache=cache,
            agent_graph=agent_graph,
            question=question,
            thread_id=thread_id,
            use_cache=payload.use_cache,
            has_active_memory=has_active_memory,
        )
        if cached_response is not None:
            yield _sse_event("stage", {"node": "cache", "label": "Matched in Upstash Redis cache"})
            if cached_response.validated_sql:
                yield _sse_event("sql", {"sql": cached_response.validated_sql})
            if cached_response.query_result is not None:
                yield _sse_event("table", {"rows": cached_response.query_result})
            for chunk in _chunk_text(cached_response.final_answer):
                yield _sse_event("token", {"text": chunk})
                time.sleep(0.012)

            telemetry.record_event(
                endpoint="/query/stream",
                thread_id=thread_id,
                question=question,
                intent=cached_response.intent,
                cache_hit=True,
                models_used=[],
                fallback_used=False,
                retry_count=0,
                guard_passed=cached_response.guard_passed,
                latency_seconds=cached_response.latency_seconds,
                status_code=200,
            )
            yield _sse_event("done", {
                **cached_response.model_dump(),
                "quota": telemetry.get_quota_status(),
            })
            return

        out_queue: queue.Queue[Optional[str]] = queue.Queue()
        stage_labels = {
            "router_node": "Classifying intent",
            "schema_linker_node": "Linking Star Schema tables",
            "sql_gen_node": "Generating DuckDB SQL",
            "sql_guard_node": "Validating SQL AST security",
            "execute_sql_node": "Executing read-only DuckDB query",
            "synthesize_node": "Summarizing findings",
            "direct_reply_node": "Preparing response",
            "update_memory_node": "Updating 6-turn session memory",
        }

        def _worker() -> None:
            metrics: dict[str, Any] = {
                "latency_seconds": 0.0,
                "fallback_used": False,
                "fallback_count": 0,
                "models_used": [],
                "fallback_reasons": [],
                "guard_passed": None,
                "retry_count": 0,
            }
            token = _RUN_METRICS.set(metrics)
            started = time.perf_counter()
            merged_state: dict[str, Any] = {
                "question": question,
                "retry_count": 0,
                "max_retries": MAX_RETRIES,
            }
            try:
                with trace_agent_run(question=question, thread_id=thread_id, user_id=payload.user_id) as trace:
                    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
                    if trace.callbacks:
                        config["callbacks"] = trace.callbacks

                    for update in agent_graph.stream(merged_state, config=config, stream_mode="updates"):
                        for node_name, node_out in update.items():
                            if isinstance(node_out, dict):
                                merged_state.update(node_out)
                            label = stage_labels.get(node_name, node_name)
                            if node_name == "router_node" and merged_state.get("intent"):
                                label = f"Intent: {merged_state['intent']}"
                            elif node_name == "sql_gen_node" and merged_state.get("retry_count"):
                                label = f"Refining SQL (retry {merged_state['retry_count']}/{MAX_RETRIES})"
                            out_queue.put(_sse_event("stage", {"node": node_name, "label": label}))

                            if node_name == "sql_guard_node" and isinstance(node_out, dict) and node_out.get("validated_sql"):
                                out_queue.put(_sse_event("sql", {"sql": node_out["validated_sql"]}))
                            if node_name == "execute_sql_node" and isinstance(node_out, dict) and node_out.get("query_result") is not None:
                                out_queue.put(_sse_event("table", {"rows": node_out["query_result"]}))
                            if node_name in {"synthesize_node", "direct_reply_node"} and isinstance(node_out, dict) and node_out.get("final_answer"):
                                for chunk in _chunk_text(node_out["final_answer"]):
                                    out_queue.put(_sse_event("token", {"text": chunk}))
                                    time.sleep(0.012)

                    elapsed = round(time.perf_counter() - started, 4)
                    metrics["latency_seconds"] = elapsed
                    metrics["guard_passed"] = _determine_guard_passed(merged_state)
                    metrics["retry_count"] = int(merged_state.get("retry_count", 0))
                    trace.finalize(merged_state, elapsed, metrics=metrics)

                cache_ttl_seconds, final_bypass_reason = _maybe_store_cache(
                    cache=cache,
                    question=question,
                    result=merged_state,
                    metrics=metrics,
                    use_cache=payload.use_cache,
                    has_active_memory=has_active_memory,
                    current_bypass_reason=cache_bypass_reason,
                )
                updated_turns = get_session_turns(agent_graph, thread_id)
                resp = QueryResponse(
                    thread_id=thread_id,
                    question=question,
                    intent=merged_state.get("intent"),
                    validated_sql=merged_state.get("validated_sql"),
                    query_result=merged_state.get("query_result"),
                    final_answer=merged_state.get("final_answer") or "",
                    cache_hit=False,
                    cache_bypass_reason=final_bypass_reason,
                    cache_ttl_seconds=cache_ttl_seconds,
                    cache_ttl_remaining_seconds=cache_ttl_seconds,
                    used_memory=has_active_memory,
                    memory_turn_count=len(updated_turns),
                    guard_passed=metrics.get("guard_passed"),
                    retry_count=metrics.get("retry_count", 0),
                    fallback_used=metrics.get("fallback_used", False),
                    models_used=metrics.get("models_used", []),
                    latency_seconds=elapsed,
                )
                telemetry.record_event(
                    endpoint="/query/stream",
                    thread_id=thread_id,
                    question=question,
                    intent=resp.intent,
                    cache_hit=False,
                    models_used=resp.models_used,
                    fallback_used=resp.fallback_used,
                    retry_count=resp.retry_count,
                    guard_passed=resp.guard_passed,
                    security_blocked=bool(merged_state.get("security_blocked")),
                    latency_seconds=resp.latency_seconds,
                    status_code=200,
                    error=merged_state.get("error_message"),
                )
                out_queue.put(_sse_event("done", {
                    **resp.model_dump(),
                    "quota": telemetry.get_quota_status(),
                }))
            except Exception as exc:
                telemetry.record_event(
                    endpoint="/query/stream",
                    thread_id=thread_id,
                    question=question,
                    models_used=metrics.get("models_used", []),
                    fallback_used=bool(metrics.get("fallback_used")),
                    latency_seconds=round(time.perf_counter() - started, 4),
                    status_code=500,
                    error=str(exc),
                )
                out_queue.put(_sse_event("error", {"code": "agent_error", "message": str(exc)}))
            finally:
                _RUN_METRICS.reset(token)
                out_queue.put(None)

        worker_thread = threading.Thread(target=_worker, daemon=True)
        worker_thread.start()
        while True:
            frame = out_queue.get()
            if frame is None:
                break
            yield frame

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _chunk_text(text: str, words_per_chunk: int = 3) -> list[str]:
    """Splits text into small whitespace-preserving chunks for smooth SSE streaming."""
    if not text:
        return []
    tokens = text.split(" ")
    chunks: list[str] = []
    for idx in range(0, len(tokens), words_per_chunk):
        piece = " ".join(tokens[idx:idx + words_per_chunk])
        if idx + words_per_chunk < len(tokens):
            piece += " "
        chunks.append(piece)
    return chunks


@app.get("/api/dashboard")
def dashboard_endpoint(
    year: Optional[int] = Query(default=None),
    status: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    """Returns DuckDB KPIs and chart breakdowns for the Executive Dashboard."""
    try:
        return get_dashboard_data(year=year, order_status=status)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dashboard query failed: {exc}") from exc


@app.get("/api/observability")
def observability_endpoint(
    limit: int = Query(default=100, ge=1, le=500),
    report: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    """Returns live API RPM, daily quota usage, request logs, and evaluation reports."""
    return _get_telemetry(app).get_snapshot(limit_logs=limit, selected_report=report)


@app.get("/api/schema")
def schema_endpoint() -> dict[str, Any]:
    """Returns Star Schema DDL and live table row counts."""
    counts: dict[str, int] = {}
    with get_connection(read_only=True) as conn:
        for table_name in SCHEMA_CATALOG:
            counts[table_name] = int(conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
    return {
        "tables": [
            {"name": name, "row_count": counts.get(name, 0), "ddl": ddl.strip()}
            for name, ddl in SCHEMA_CATALOG.items()
        ]
    }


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


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Serves the HTML/CSS/JS frontend application."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(index_path)
