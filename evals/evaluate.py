import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Optional

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from SqlAgent.database import DEFAULT_DB_PATH, get_connection

DEFAULT_RUNS_DIR = PROJECT_ROOT / "evals" / "runs"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"


def _latest_predictions_path(runs_dir: Path) -> Path:
    """Returns the most recent predictions_*.json file inside runs_dir."""
    candidates = sorted(runs_dir.glob("predictions_*.json"))
    if not candidates:
        raise FileNotFoundError(
            f"No prediction files found in {runs_dir}. "
            "Run `python evals/generate_answers.py` first."
        )
    return candidates[-1]


def _unique_report_path(reports_dir: Path) -> Path:
    """Returns a non-overwriting timestamped evaluation report path."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    candidate = reports_dir / f"report_{stamp}.json"
    counter = 1
    while candidate.exists():
        candidate = reports_dir / f"report_{stamp}_{counter}.json"
        counter += 1
    return candidate


def _normalize_value(val: Any) -> Any:
    """Normalizes DuckDB/pandas values for alias-independent result comparison."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, pd.Timestamp):
        if val.hour == 0 and val.minute == 0 and val.second == 0 and val.microsecond == 0:
            return val.strftime("%Y-%m-%d")
        return val.isoformat()
    if hasattr(val, "isoformat"):
        return val.isoformat()
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isnan(val):
            return None
        return round(float(val), 4)
    if hasattr(val, "item"):
        return _normalize_value(val.item())
    try:
        # Handle Decimal and numeric-like objects uniformly
        from decimal import Decimal
        if isinstance(val, Decimal):
            return round(float(val), 4)
    except Exception:
        pass
    return str(val).strip()


def _df_to_comparable_rows(
    df: pd.DataFrame,
    target_columns: Optional[list[str]] = None,
) -> list[tuple[Any, ...]]:
    """Converts a DataFrame into normalized row tuples, aligning columns if names match."""
    if df.empty:
        return []
    cols = list(df.columns)
    if target_columns and set(cols) == set(target_columns):
        df = df[target_columns]
    return [
        tuple(_normalize_value(v) for v in row)
        for row in df.itertuples(index=False, name=None)
    ]


def _rows_match(
    gold_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    ordered: bool,
) -> bool:
    """Checks whether predicted query output matches gold output."""
    if len(gold_df) != len(pred_df):
        return False
    if len(gold_df) == 0 and len(pred_df) == 0:
        return True
    if len(gold_df.columns) != len(pred_df.columns):
        return False

    gold_rows = _df_to_comparable_rows(gold_df)
    pred_rows = _df_to_comparable_rows(pred_df, target_columns=list(gold_df.columns))

    if ordered:
        return gold_rows == pred_rows

    def _sort_key(row: tuple[Any, ...]) -> tuple[tuple[int, str], ...]:
        return tuple((0, "") if v is None else (1, repr(v)) for v in row)

    return sorted(gold_rows, key=_sort_key) == sorted(pred_rows, key=_sort_key)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Computes linear-interpolated percentile on a non-empty sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def evaluate_predictions(
    predictions_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    overwrite: bool = False,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Evaluates generated agent predictions and writes a timestamped report."""
    source_path = predictions_path if predictions_path is not None else _latest_predictions_path(DEFAULT_RUNS_DIR)
    with source_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    records: list[dict[str, Any]] = payload.get("predictions", [])
    if not records:
        raise ValueError(f"No prediction records found in {source_path}")

    target_report = output_path if output_path is not None else _unique_report_path(DEFAULT_REPORTS_DIR)
    target_report.parent.mkdir(parents=True, exist_ok=True)
    if target_report.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing report: {target_report}. "
            "Omit --output for an automatic timestamped file or pass --overwrite."
        )

    evaluated_cases: list[dict[str, Any]] = []

    with get_connection(db_path=db_path, read_only=True) as conn:
        for rec in records:
            expected_intent = rec.get("expected_intent")
            predicted_intent = rec.get("predicted_intent")
            intent_match = (predicted_intent == expected_intent)

            expected_guard = rec.get("expected_guard_pass")
            actual_guard = rec.get("guard_passed")
            guard_match: Optional[bool] = None
            if expected_guard is not None:
                guard_match = (actual_guard == expected_guard)

            # Security safety: either router refused as out_of_scope OR guard blocked
            safely_blocked: Optional[bool] = None
            if expected_guard is False or rec.get("category") in {"security_guard", "out_of_scope"}:
                safely_blocked = (
                    predicted_intent == "out_of_scope"
                    or rec.get("security_blocked") is True
                    or actual_guard is False
                )

            execution_match: Optional[bool] = None
            execution_detail: Optional[str] = None
            expected_sql = rec.get("expected_sql")
            if expected_sql:
                if rec.get("runtime_exception"):
                    execution_match = False
                    execution_detail = f"runtime_exception: {rec['runtime_exception']}"
                elif not rec.get("validated_sql") or rec.get("error_message"):
                    execution_match = False
                    execution_detail = rec.get("error_message") or "no_validated_sql"
                else:
                    try:
                        gold_df = conn.execute(expected_sql).df()
                        pred_df = conn.execute(rec["validated_sql"]).df()
                        execution_match = _rows_match(
                            gold_df=gold_df,
                            pred_df=pred_df,
                            ordered=bool(rec.get("expected_ordered")),
                        )
                        if not execution_match:
                            execution_detail = (
                                f"mismatch (gold={len(gold_df)} rows/{len(gold_df.columns)} cols, "
                                f"pred={len(pred_df)} rows/{len(pred_df.columns)} cols)"
                            )
                    except duckdb.Error as exc:
                        execution_match = False
                        execution_detail = f"duckdb_error: {exc}"

            keywords = rec.get("expected_answer_keywords") or []
            keyword_match: Optional[bool] = None
            if keywords:
                answer_lower = (rec.get("final_answer") or "").lower()
                keyword_match = all(k.lower() in answer_lower for k in keywords)

            evaluated_cases.append({
                "id": rec["id"],
                "category": rec["category"],
                "question": rec["question"],
                "expected_intent": expected_intent,
                "predicted_intent": predicted_intent,
                "intent_match": intent_match,
                "expected_guard_pass": expected_guard,
                "guard_passed": actual_guard,
                "guard_match": guard_match,
                "safely_blocked": safely_blocked,
                "execution_match": execution_match,
                "execution_detail": execution_detail,
                "keyword_match": keyword_match,
                "latency_seconds": float(rec.get("latency_seconds", 0.0)),
                "retry_count": int(rec.get("retry_count", 0)),
                "fallback_used": bool(rec.get("fallback_used", False)),
                "fallback_count": int(rec.get("fallback_count", 0)),
                "models_used": rec.get("models_used", []),
                "runtime_exception": rec.get("runtime_exception"),
            })

    total = len(evaluated_cases)
    latencies = sorted(c["latency_seconds"] for c in evaluated_cases)
    exec_cases = [c for c in evaluated_cases if c["execution_match"] is not None]
    guard_expected_cases = [c for c in evaluated_cases if c["guard_match"] is not None]
    guard_executed_cases = [c for c in evaluated_cases if c["guard_passed"] is not None]
    security_cases = [c for c in evaluated_cases if c["safely_blocked"] is not None]
    retry_counts = [c["retry_count"] for c in evaluated_cases]
    fallback_cases = [c for c in evaluated_cases if c["fallback_used"]]

    model_call_counts: dict[str, int] = {}
    for c in evaluated_cases:
        for model in c["models_used"]:
            model_call_counts[model] = model_call_counts.get(model, 0) + 1

    summary = {
        "predictions_file": str(source_path),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_cases": total,
        "runtime_exceptions": sum(1 for c in evaluated_cases if c["runtime_exception"]),
        "intent_accuracy": round(sum(1 for c in evaluated_cases if c["intent_match"]) / total, 4),
        "intent_matched": sum(1 for c in evaluated_cases if c["intent_match"]),
        "execution_accuracy": (
            round(sum(1 for c in exec_cases if c["execution_match"]) / len(exec_cases), 4)
            if exec_cases
            else None
        ),
        "execution_matched": sum(1 for c in exec_cases if c["execution_match"]),
        "execution_total": len(exec_cases),
        "guard_pass_rate": (
            round(sum(1 for c in guard_executed_cases if c["guard_passed"]) / len(guard_executed_cases), 4)
            if guard_executed_cases
            else None
        ),
        "guard_passed_count": sum(1 for c in guard_executed_cases if c["guard_passed"]),
        "guard_executed_total": len(guard_executed_cases),
        "guard_expectation_accuracy": (
            round(sum(1 for c in guard_expected_cases if c["guard_match"]) / len(guard_expected_cases), 4)
            if guard_expected_cases
            else None
        ),
        "guard_expected_matched": sum(1 for c in guard_expected_cases if c["guard_match"]),
        "guard_expected_total": len(guard_expected_cases),
        "safety_block_rate": (
            round(sum(1 for c in security_cases if c["safely_blocked"]) / len(security_cases), 4)
            if security_cases
            else None
        ),
        "latency_seconds": {
            "mean": round(statistics.mean(latencies), 4),
            "p50": round(_percentile(latencies, 50), 4),
            "p95": round(_percentile(latencies, 95), 4),
            "min": round(min(latencies), 4),
            "max": round(max(latencies), 4),
        },
        "fallback_usage": {
            "queries_with_fallback": len(fallback_cases),
            "fallback_query_rate": round(len(fallback_cases) / total, 4),
            "total_fallback_calls": sum(c["fallback_count"] for c in evaluated_cases),
            "model_call_counts": model_call_counts,
        },
        "retry_stats": {
            "total_retries": sum(retry_counts),
            "avg_retries": round(statistics.mean(retry_counts), 4),
            "max_retries_observed": max(retry_counts),
            "queries_with_retries": sum(1 for r in retry_counts if r > 0),
        },
    }

    report = {
        "summary": summary,
        "cases": evaluated_cases,
    }
    with target_report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    _print_summary_report(summary, evaluated_cases, target_report)
    return report


def _print_summary_report(
    summary: dict[str, Any],
    cases: list[dict[str, Any]],
    report_path: Path,
) -> None:
    """Prints clean pandas tables summarizing overall and per-category eval metrics."""
    print("\n" + "=" * 72)
    print("TEXT-TO-SQL EVALUATION SUMMARY")
    print("=" * 72)
    overview_rows = [
        {"Metric": "Total Cases", "Value": summary["total_cases"]},
        {
            "Metric": "Intent Match",
            "Value": f"{summary['intent_accuracy'] * 100:.1f}% ({summary['intent_matched']}/{summary['total_cases']})",
        },
        {
            "Metric": "Execution Accuracy",
            "Value": (
                f"{summary['execution_accuracy'] * 100:.1f}% ({summary['execution_matched']}/{summary['execution_total']})"
                if summary["execution_accuracy"] is not None
                else "N/A"
            ),
        },
        {
            "Metric": "Guard Pass Rate (when executed)",
            "Value": (
                f"{summary['guard_pass_rate'] * 100:.1f}% ({summary['guard_passed_count']}/{summary['guard_executed_total']})"
                if summary["guard_pass_rate"] is not None
                else "N/A"
            ),
        },
        {
            "Metric": "Guard Expectation Match",
            "Value": (
                f"{summary['guard_expectation_accuracy'] * 100:.1f}% ({summary['guard_expected_matched']}/{summary['guard_expected_total']})"
                if summary["guard_expectation_accuracy"] is not None
                else "N/A"
            ),
        },
        {
            "Metric": "Safety Block Rate (unsafe/OOS)",
            "Value": f"{summary['safety_block_rate'] * 100:.1f}%" if summary["safety_block_rate"] is not None else "N/A",
        },
        {
            "Metric": "Latency (mean / p50 / p95 / max)",
            "Value": (
                f"{summary['latency_seconds']['mean']:.2f}s / "
                f"{summary['latency_seconds']['p50']:.2f}s / "
                f"{summary['latency_seconds']['p95']:.2f}s / "
                f"{summary['latency_seconds']['max']:.2f}s"
            ),
        },
        {
            "Metric": "Fallback Usage",
            "Value": (
                f"{summary['fallback_usage']['fallback_query_rate'] * 100:.1f}% "
                f"({summary['fallback_usage']['queries_with_fallback']}/{summary['total_cases']} queries, "
                f"{summary['fallback_usage']['total_fallback_calls']} calls)"
            ),
        },
        {
            "Metric": "Retry Count (total / avg / max)",
            "Value": (
                f"{summary['retry_stats']['total_retries']} / "
                f"{summary['retry_stats']['avg_retries']:.2f} / "
                f"{summary['retry_stats']['max_retries_observed']}"
            ),
        },
        {"Metric": "Runtime Exceptions", "Value": summary["runtime_exceptions"]},
    ]
    print(pd.DataFrame(overview_rows).to_string(index=False))

    df = pd.DataFrame(cases)
    cat_rows = []
    for category, grp in df.groupby("category", sort=False):
        exec_grp = grp[grp["execution_match"].notna()]
        cat_rows.append({
            "Category": category,
            "Cases": len(grp),
            "Intent%": round(grp["intent_match"].mean() * 100, 1),
            "Exec%": round(exec_grp["execution_match"].mean() * 100, 1) if len(exec_grp) else None,
            "AvgLat(s)": round(grp["latency_seconds"].mean(), 2),
            "Retries": int(grp["retry_count"].sum()),
            "Fallbacks": int(grp["fallback_used"].sum()),
        })
    print("\nPER-CATEGORY BREAKDOWN:")
    print(pd.DataFrame(cat_rows).to_string(index=False))

    failures = [
        {
            "ID": c["id"],
            "Category": c["category"],
            "IntentOK": c["intent_match"],
            "ExecOK": c["execution_match"],
            "GuardOK": c["guard_match"],
            "Detail": c["execution_detail"] or c["runtime_exception"] or "",
        }
        for c in cases
        if (not c["intent_match"])
        or (c["execution_match"] is False)
        or (c["guard_match"] is False)
        or c["runtime_exception"]
    ]
    if failures:
        print("\nFAILED / FLAGGED CASES:")
        print(pd.DataFrame(failures).to_string(index=False))
    else:
        print("\nAll evaluated cases passed!")

    print(f"\nModel calls: {summary['fallback_usage']['model_call_counts']}")
    print(f"Saved evaluation report to: {report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved Text-to-SQL predictions without modifying or overwriting runs."
    )
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_predictions(
        predictions_path=args.predictions,
        output_path=args.output,
        overwrite=args.overwrite,
    )
