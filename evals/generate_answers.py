import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Optional
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from SqlAgent.agent import build_text_to_sql_graph, invoke_with_metrics

DEFAULT_DATASET_PATH = PROJECT_ROOT / "evals" / "dataset.json"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "evals" / "runs"


def _unique_output_path(runs_dir: Path) -> Path:
    """Returns a non-overwriting timestamped predictions path inside runs_dir."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    candidate = runs_dir / f"predictions_{stamp}.json"
    counter = 1
    while candidate.exists():
        candidate = runs_dir / f"predictions_{stamp}_{counter}.json"
        counter += 1
    return candidate


def generate_predictions(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Optional[Path] = None,
    overwrite: bool = False,
    limit: Optional[int] = None,
    categories: Optional[set[str]] = None,
) -> Path:
    """Runs the Text-to-SQL agent across the eval dataset and writes predictions JSON."""
    with dataset_path.open("r", encoding="utf-8") as f:
        dataset: list[dict[str, Any]] = json.load(f)

    if categories:
        dataset = [row for row in dataset if row.get("category") in categories]
    if limit is not None:
        dataset = dataset[:limit]

    target_path = output_path if output_path is not None else _unique_output_path(DEFAULT_RUNS_DIR)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing predictions file: {target_path}. "
            "Omit --output for an automatic timestamped file or pass --overwrite."
        )

    app = build_text_to_sql_graph()
    run_id = uuid.uuid4().hex[:8]
    group_threads: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    total = len(dataset)

    for idx, case in enumerate(dataset, start=1):
        session_group = case.get("session_group")
        if session_group:
            if session_group not in group_threads:
                group_threads[session_group] = f"eval-{run_id}-group-{session_group}"
            thread_id = group_threads[session_group]
        else:
            thread_id = f"eval-{run_id}-{case['id']}"

        record: dict[str, Any] = {
            **case,
            "thread_id": thread_id,
            "predicted_intent": None,
            "validated_sql": None,
            "query_result": None,
            "final_answer": None,
            "error_message": None,
            "security_blocked": False,
            "guard_passed": None,
            "retry_count": 0,
            "latency_seconds": 0.0,
            "fallback_used": False,
            "fallback_count": 0,
            "models_used": [],
            "fallback_reasons": [],
            "runtime_exception": None,
        }

        try:
            result, metrics = invoke_with_metrics(
                app=app,
                question=case["question"],
                thread_id=thread_id,
                user_id="eval_runner",
            )
            record.update({
                "predicted_intent": result.get("intent"),
                "validated_sql": result.get("validated_sql"),
                "query_result": result.get("query_result"),
                "final_answer": result.get("final_answer"),
                "error_message": result.get("error_message"),
                "security_blocked": bool(result.get("security_blocked")),
                "guard_passed": metrics["guard_passed"],
                "retry_count": metrics["retry_count"],
                "latency_seconds": metrics["latency_seconds"],
                "fallback_used": metrics["fallback_used"],
                "fallback_count": metrics["fallback_count"],
                "models_used": metrics["models_used"],
                "fallback_reasons": metrics["fallback_reasons"],
            })
        except Exception as exc:
            record["runtime_exception"] = str(exc)

        records.append(record)
        status = (
            f"EXCEPTION ({record['runtime_exception'][:60]})"
            if record["runtime_exception"]
            else (
                f"intent={record['predicted_intent']} | "
                f"guard={record['guard_passed']} | "
                f"retries={record['retry_count']} | "
                f"fallback={record['fallback_used']} | "
                f"{record['latency_seconds']:.2f}s"
            )
        )
        print(f"[{idx}/{total}] {case['id']} ({case['category']}): {status}")

    payload = {
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "total_cases": len(records),
        "predictions": records,
    }
    with target_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved predictions to: {target_path}")
    return target_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Text-to-SQL agent answers for the evaluation dataset."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="Comma-separated list of categories to run (optional).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    selected_categories = (
        {c.strip() for c in args.categories.split(",") if c.strip()}
        if args.categories
        else None
    )
    generate_predictions(
        dataset_path=args.dataset,
        output_path=args.output,
        overwrite=args.overwrite,
        limit=args.limit,
        categories=selected_categories,
    )
