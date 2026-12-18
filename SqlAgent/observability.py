from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from typing import Any, Iterator, Optional

from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler


def _normalize_langfuse_env() -> None:
    """Maps legacy LANGFUSE_HOST to LANGFUSE_BASE_URL when needed."""
    if not os.getenv("LANGFUSE_BASE_URL") and os.getenv("LANGFUSE_HOST"):
        os.environ["LANGFUSE_BASE_URL"] = os.environ["LANGFUSE_HOST"]


def is_langfuse_enabled() -> bool:
    """Returns True when both Langfuse public and secret keys are configured."""
    _normalize_langfuse_env()
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def flush_observability() -> None:
    """Flushes pending Langfuse telemetry if Langfuse is configured."""
    if not is_langfuse_enabled():
        return
    try:
        get_client().flush()
    except Exception:
        pass


@dataclass
class TraceSession:
    """Holds per-run LangChain callbacks and records final run metrics to Langfuse."""

    callbacks: list[Any] = field(default_factory=list)
    _client: Any = None
    _observation: Any = None

    @property
    def trace_id(self) -> Optional[str]:
        """Returns the active trace ID when a Langfuse trace is open."""
        if self._client is not None and hasattr(self._client, "get_current_trace_id"):
            try:
                return self._client.get_current_trace_id()
            except Exception:
                return None
        for cb in self.callbacks:
            if hasattr(cb, "last_trace_id") and cb.last_trace_id:
                return cb.last_trace_id
        return None

    def finalize(
        self,
        result: dict[str, Any],
        elapsed_seconds: float,
        metrics: Optional[dict[str, Any]] = None,
    ) -> None:
        """Records final query output, error status, and evaluation scores on the trace."""
        if self._observation is None or self._client is None:
            return

        intent = result.get("intent")
        error_message = result.get("error_message")
        security_blocked = bool(result.get("security_blocked"))
        retry_count = int(result.get("retry_count", 0))
        query_result = result.get("query_result")
        run_metrics = metrics or {}

        level = "WARNING" if security_blocked else ("ERROR" if error_message else "DEFAULT")
        self._observation.update(
            output={
                "intent": intent,
                "validated_sql": result.get("validated_sql"),
                "row_count": len(query_result) if query_result is not None else None,
                "final_answer": result.get("final_answer"),
            },
            metadata={
                "retry_count": retry_count,
                "security_blocked": security_blocked,
                "error_message": error_message,
                "elapsed_seconds": round(elapsed_seconds, 3),
                "fallback_used": run_metrics.get("fallback_used", False),
                "fallback_count": run_metrics.get("fallback_count", 0),
                "models_used": run_metrics.get("models_used", []),
            },
            level=level,
            status_message=error_message,
        )

        if intent == "data_query":
            sql_success = 1.0 if (result.get("validated_sql") and not error_message and not security_blocked) else 0.0
            self._client.score_current_trace(
                name="sql_success",
                value=sql_success,
                data_type="BOOLEAN",
                comment="1 if SQL passed guard and executed without error",
            )
            self._client.score_current_trace(
                name="retry_count",
                value=float(retry_count),
                data_type="NUMERIC",
            )


@contextmanager
def trace_agent_run(
    question: str,
    thread_id: str,
    user_id: Optional[str] = None,
) -> Iterator[TraceSession]:
    """Context manager wrapping a single agent invocation with Langfuse tracing."""
    if not is_langfuse_enabled():
        yield TraceSession()
        return

    client = get_client()
    tags = ["text-to-sql", "langgraph", "duckdb"]
    with client.start_as_current_observation(
        name="text_to_sql_agent",
        as_type="agent",
        input={"question": question},
    ) as root_obs:
        with propagate_attributes(
            session_id=thread_id,
            user_id=user_id,
            tags=tags,
            trace_name="text_to_sql_agent",
        ):
            handler = CallbackHandler()
            session = TraceSession(
                callbacks=[handler],
                _client=client,
                _observation=root_obs,
            )
            try:
                yield session
            except Exception as exc:
                root_obs.update(level="ERROR", status_message=str(exc))
                raise
            finally:
                try:
                    client.flush()
                except Exception:
                    pass
