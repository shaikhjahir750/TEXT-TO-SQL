from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_TELEMETRY_PATH = DATA_DIR / "telemetry_log.json"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"
DAILY_API_LIMIT = int(os.getenv("DAILY_API_LIMIT", "250"))
MAX_STORED_LOGS = 500


class TelemetryManager:
    """Thread-safe persistent telemetry, RPM tracker, and daily API call limiter."""

    def __init__(
        self,
        storage_path: Path = DEFAULT_TELEMETRY_PATH,
        reports_dir: Path = DEFAULT_REPORTS_DIR,
        daily_limit: int = DAILY_API_LIMIT,
    ) -> None:
        self.storage_path = storage_path
        self.reports_dir = reports_dir
        self.daily_limit = daily_limit
        self._lock = threading.Lock()
        self._state = self._load()

    @staticmethod
    def _today_str() -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def _empty_state(self) -> dict[str, Any]:
        return {
            "date": self._today_str(),
            "daily_llm_calls": 0,
            "logs": [],
        }

    def _load(self) -> dict[str, Any]:
        if not self.storage_path.exists():
            return self._empty_state()
        try:
            with self.storage_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return self._empty_state()
            data.setdefault("date", self._today_str())
            data.setdefault("daily_llm_calls", 0)
            data.setdefault("logs", [])
            return data
        except Exception:
            return self._empty_state()

    def _roll_day_if_needed(self) -> None:
        today = self._today_str()
        if self._state.get("date") != today:
            self._state["date"] = today
            self._state["daily_llm_calls"] = 0

    def _save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.storage_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(self._state, f, indent=2, ensure_ascii=False)
        tmp_path.replace(self.storage_path)

    def get_quota_status(self) -> dict[str, Any]:
        """Returns current daily API call quota usage and limit flag."""
        with self._lock:
            self._roll_day_if_needed()
            used = int(self._state.get("daily_llm_calls", 0))
            remaining = max(0, self.daily_limit - used)
            return {
                "date": self._state["date"],
                "daily_limit": self.daily_limit,
                "daily_calls_used": used,
                "daily_calls_remaining": remaining,
                "limit_reached": used >= self.daily_limit,
            }

    def check_quota(self) -> tuple[bool, dict[str, Any]]:
        """Checks whether another request is allowed under the daily call limit."""
        quota = self.get_quota_status()
        return (not quota["limit_reached"]), quota

    def record_event(
        self,
        *,
        endpoint: str,
        thread_id: str,
        question: str,
        intent: Optional[str] = None,
        cache_hit: bool = False,
        models_used: Optional[list[str]] = None,
        fallback_used: bool = False,
        retry_count: int = 0,
        guard_passed: Optional[bool] = None,
        security_blocked: bool = False,
        latency_seconds: float = 0.0,
        status_code: int = 200,
        error: Optional[str] = None,
    ) -> dict[str, Any]:
        """Appends a request log entry and updates today's API call counter."""
        models = list(models_used or [])
        llm_calls = len(models)

        now_dt = datetime.now()
        entry = {
            "id": uuid.uuid4().hex[:10],
            "timestamp_iso": now_dt.isoformat(timespec="seconds"),
            "timestamp_epoch": time.time(),
            "date": now_dt.strftime("%Y-%m-%d"),
            "endpoint": endpoint,
            "thread_id": thread_id,
            "question": question,
            "intent": intent,
            "cache_hit": cache_hit,
            "models_used": models,
            "llm_calls": llm_calls,
            "fallback_used": fallback_used,
            "retry_count": retry_count,
            "guard_passed": guard_passed,
            "security_blocked": security_blocked,
            "latency_seconds": round(latency_seconds, 4),
            "status_code": status_code,
            "error": error,
        }

        with self._lock:
            self._roll_day_if_needed()
            self._state["daily_llm_calls"] = int(self._state.get("daily_llm_calls", 0)) + llm_calls
            logs = list(self._state.get("logs") or [])
            logs.append(entry)
            if len(logs) > MAX_STORED_LOGS:
                logs = logs[-MAX_STORED_LOGS:]
            self._state["logs"] = logs
            self._save()

        return entry

    def load_eval_reports(self, selected_report: Optional[str] = None) -> dict[str, Any]:
        """Loads available evaluation reports and returns the active report summary."""
        if not self.reports_dir.exists():
            return {"available_reports": [], "selected_report": None, "report": None}

        files = sorted(self.reports_dir.glob("report_*.json"), reverse=True)
        names = [f.name for f in files]
        if not files:
            return {"available_reports": [], "selected_report": None, "report": None}

        target = files[0]
        if selected_report and selected_report in names:
            target = self.reports_dir / selected_report

        try:
            with target.open("r", encoding="utf-8") as f:
                report_data = json.load(f)
        except Exception:
            report_data = None

        return {
            "available_reports": names,
            "selected_report": target.name,
            "report": report_data,
        }

    def get_snapshot(
        self,
        *,
        limit_logs: int = 100,
        selected_report: Optional[str] = None,
    ) -> dict[str, Any]:
        """Returns quota status, per-minute RPM metrics, recent logs, and eval report."""
        with self._lock:
            self._roll_day_if_needed()
            logs = list(self._state.get("logs") or [])
            quota = {
                "date": self._state["date"],
                "daily_limit": self.daily_limit,
                "daily_calls_used": int(self._state.get("daily_llm_calls", 0)),
                "daily_calls_remaining": max(
                    0, self.daily_limit - int(self._state.get("daily_llm_calls", 0))
                ),
                "limit_reached": int(self._state.get("daily_llm_calls", 0)) >= self.daily_limit,
            }

        now_epoch = time.time()
        now_dt = datetime.now().replace(second=0, microsecond=0)
        one_min_ago = now_epoch - 60.0

        llm_calls_last_min = sum(
            int(e.get("llm_calls", 0))
            for e in logs
            if float(e.get("timestamp_epoch", 0)) >= one_min_ago
        )
        requests_last_min = sum(
            1
            for e in logs
            if float(e.get("timestamp_epoch", 0)) >= one_min_ago
        )

        # Build 30-minute per-minute series
        buckets: dict[str, dict[str, Any]] = {}
        for offset in range(29, -1, -1):
            dt_bucket = now_dt - timedelta(minutes=offset)
            key = dt_bucket.strftime("%H:%M")
            buckets[key] = {"minute": key, "llm_calls": 0, "requests": 0}

        thirty_min_ago = (now_dt - timedelta(minutes=29)).timestamp()
        for e in logs:
            ts = float(e.get("timestamp_epoch", 0))
            if ts < thirty_min_ago:
                continue
            key = datetime.fromtimestamp(ts).strftime("%H:%M")
            if key in buckets:
                buckets[key]["llm_calls"] += int(e.get("llm_calls", 0))
                buckets[key]["requests"] += 1

        total_reqs = len(logs)
        cache_hits = sum(1 for e in logs if e.get("cache_hit"))
        fallbacks = sum(1 for e in logs if e.get("fallback_used"))
        blocked = sum(1 for e in logs if e.get("security_blocked") or e.get("status_code") == 429)
        latencies = [float(e.get("latency_seconds", 0.0)) for e in logs if e.get("status_code") == 200]
        avg_latency = round(sum(latencies) / len(latencies), 3) if latencies else 0.0

        return {
            "quota": quota,
            "rpm": {
                "llm_calls_last_minute": llm_calls_last_min,
                "requests_last_minute": requests_last_min,
                "series_last_30_minutes": list(buckets.values()),
            },
            "totals": {
                "total_requests": total_reqs,
                "total_llm_calls": sum(int(e.get("llm_calls", 0)) for e in logs),
                "cache_hits": cache_hits,
                "cache_hit_rate": round(cache_hits / total_reqs, 4) if total_reqs else 0.0,
                "fallback_queries": fallbacks,
                "blocked_or_limited": blocked,
                "avg_latency_seconds": avg_latency,
            },
            "logs": list(reversed(logs[-limit_logs:])),
            "evals": self.load_eval_reports(selected_report=selected_report),
        }
