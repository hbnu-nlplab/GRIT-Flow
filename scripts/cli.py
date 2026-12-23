from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from benchmarks.dataset import (
    load_jsonl,
    split_samples,
    validate_split,
    write_jsonl,
)
from benchmarks.evaluator import EvaluationSettings, InstructOSMEvaluator

from . import __version__
from .config import ConfigError, ReleaseConfig, load_release_config
from .async_llm import OpenAIChatClient
from .models import EvaluationResult
from .operators import OPERATOR_CATALOG, OPERATOR_DESCRIPTIONS
from .optimizer import GRITFlowOptimizer
from .optimizer_utils.store import FileRunStore
from .roles import LLMGenerator, LLMReviewer
from .runtime import ResourceManager
from .workflow import load_candidate_directory


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _implementation_sha256() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(
        [*root.glob("scripts/**/*.py"), *root.glob("benchmarks/**/*.py")]
    ):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _map_input_manifest(
    resources: ResourceManager, samples: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    manifest: dict[str, Any] = {}
    for graph_id in sorted({str(sample["graph_id"]) for sample in samples}):
        graph_path, poi_path = resources.paths(graph_id)
        manifest[graph_id] = {
            "graph_graphml": {
                "sha256": _sha256(graph_path),
                "size_bytes": graph_path.stat().st_size,
            },
            "poi_index_jsonl": {
                "sha256": _sha256(poi_path),
                "size_bytes": poi_path.stat().st_size,
            },
        }
    return manifest


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(_json(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_aflow_test_projection(output: Path, result: EvaluationResult) -> None:
    """Mirror a canonical evaluation into the AFlow-shaped test layout."""

    match = re.fullmatch(r"round_(\d+)", output.parent.name)
    if output.parent.parent.name != "workflows_test" or match is None:
        return
    round_id = int(match.group(1))
    if round_id < 1:
        raise ValueError("AFlow test output round must be positive")
    _write_json(output.parent / "log.json", FileRunStore.aflow_log(result.samples))
    results_path = output.parent.parent / "results.json"
    existing: list[dict[str, Any]] = []
    if results_path.exists():
        loaded = json.loads(results_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list) or any(
            not isinstance(row, dict) for row in loaded
        ):
            raise ValueError(f"invalid workspace test results file: {results_path}")
        existing = [row for row in loaded if int(row.get("round", -1)) != round_id]
    existing.append(
        {
            "round": round_id,
            "score": result.score,
            "avg_cost": (
                result.cost_usd / result.sample_count if result.sample_count else 0.0
            ),
            "total_cost": result.cost_usd,
            "time": datetime.now(timezone.utc).isoformat(),
        }
    )
    existing.sort(key=lambda row: int(row["round"]))
    _write_json(results_path, existing)


def _aggregate_stored_usage(
    store: FileRunStore, records: Sequence[Any]
) -> dict[str, dict[str, int | float]]:
    fields = (
        "input_tokens",
        "output_tokens",
        "requests",
        "successful_requests",
        "cost_usd",
    )
    totals: dict[str, dict[str, int | float]] = {
        role: {field: 0.0 if field == "cost_usd" else 0 for field in fields}
        for role in ("optimizer", "executor")
    }
    for record in records:
        trace = store.load_trace(record.round_id)
        before = trace.get("usage_before") or {}
        after = trace.get("usage_after") or {}
        for role in totals:
            role_before = before.get(role) or {}
            role_after = after.get(role) or {}
            for field in fields:
                delta = role_after.get(field, 0) - role_before.get(field, 0)
                if delta < 0:
                    raise ValueError(
                        f"negative stored usage delta for round {record.round_id}: "
                        f"{role}.{field}"
                    )
                totals[role][field] += delta
    return totals


def _settings(config: ReleaseConfig) -> EvaluationSettings:
    return EvaluationSettings(
        concurrency=config.evaluation.concurrency,
        timeout_seconds=config.evaluation.timeout_seconds,
        retries=config.evaluation.retries,
        max_llm_calls_per_sample=config.evaluation.max_llm_calls_per_sample,
        max_prompt_chars=config.evaluation.max_prompt_chars,
        max_prediction_chars=config.evaluation.max_prediction_chars,
    )


def _select_samples(
    config: ReleaseConfig, *, split: str, limit: int | None = None
) -> list[dict[str, Any]]:
    path = (
        config.dataset.validation_path
        if split == "validation"
        else config.dataset.test_path
    )
    samples = load_jsonl(path)
    configured_limit = config.dataset.validation_limit if split == "validation" else None
    selected_limit = limit if limit is not None else configured_limit
    selected = samples if selected_limit is None else samples[:selected_limit]
    if not selected:
        raise ValueError(f"selected {split} split is empty: {path}")
    return selected


def command_split(args: argparse.Namespace) -> int:
    source = Path(args.input).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    samples = load_jsonl(source)
    validation, test = split_samples(
        samples, validation_ratio=args.validation_ratio, seed=args.seed
    )
    report = validate_split(validation, test)
    if not report["valid"]:
        raise RuntimeError(f"generated split failed validation: {report}")
    validation_path = output / "validation.jsonl"
    test_path = output / "test.jsonl"
    write_jsonl(validation_path, validation)
    write_jsonl(test_path, test)
    manifest = {
        "schema_version": 1,
        "source": {"filename": source.name, "sha256": _sha256(source)},
        "algorithm": {
            "group_by": ["graph_id", "type"],
            "sort_within_group": "instruction_id",
            "random_generator": "python random.Random",
            "seed": args.seed,
            "validation_ratio": args.validation_ratio,
            "final_sort": "instruction_id",
        },
        "validation": {
            "path": validation_path.name,
            "sha256": _sha256(validation_path),
            "count": len(validation),
            "type_counts": dict(sorted(Counter(row["type"] for row in validation).items())),
        },
        "test": {
            "path": test_path.name,
            "sha256": _sha256(test_path),
            "count": len(test),
            "type_counts": dict(sorted(Counter(row["type"] for row in test).items())),
        },
        "validation_report": report,
        "task_id_warning": (
            "instruction_id prefixes are dataset generation labels, not task labels; "
            "aggregate by the type field"
        ),
    }
    _write_json(output / "manifest.json", manifest)
    print(_json(manifest))
    return 0


async def _evaluate_async(args: argparse.Namespace) -> dict[str, Any]:
    config = load_release_config(args.config)
    samples = _select_samples(config, split=args.split, limit=args.limit)
    if len(samples) > 1_000 and args.limit is None and not args.allow_full_split:
        raise ValueError(
            f"refusing an implicit {len(samples)}-sample evaluation; pass --limit or "
            "--allow-full-split to acknowledge the cost"
        )
    if not getattr(args, "acknowledge_generated_code_risk", False):
        raise ValueError(
            "workflow evaluation executes generated Python; run inside an isolated "
            "resource-limited environment and pass --acknowledge-generated-code-risk"
        )
    candidate = load_candidate_directory(args.workflow)
    resources = ResourceManager(config.dataset.maps_root)
    map_inputs = _map_input_manifest(resources, samples)
    executor = OpenAIChatClient(config.executor_llm)
    evaluator = InstructOSMEvaluator(
        samples=samples,
        resources=resources,
        llm=executor,
        settings=_settings(config),
    )
    result = await evaluator.evaluate(candidate, round_id=0)
    output = Path(args.output).expanduser().resolve()
    samples_output = output.with_suffix(".samples.jsonl")
    failures_output = output.with_suffix(".failures.jsonl")
    write_jsonl(samples_output, result.samples)
    write_jsonl(failures_output, result.failures)
    _write_json(
        output,
        {
            **result.summary_dict(),
            "candidate_sha256": candidate.sha256,
            "split": args.split,
            "split_input": {
                "filename": (
                    config.dataset.validation_path.name
                    if args.split == "validation"
                    else config.dataset.test_path.name
                ),
                "sha256": _sha256(
                    config.dataset.validation_path
                    if args.split == "validation"
                    else config.dataset.test_path
                ),
                "selected_count": len(samples),
                "explicit_limit": args.limit,
                "configured_validation_sampling": (
                    config.dataset.validation_sampling
                    if args.split == "validation"
                    else None
                ),
            },
            "source_config": {
                "filename": config.source_path.name,
                "sha256": _sha256(config.source_path),
            },
            "executor": {
                "model": config.executor_llm.model,
                "endpoint_sha256": (
                    None
                    if config.executor_llm.base_url is None
                    else _text_sha256(config.executor_llm.base_url)
                ),
                "usage": asdict(executor.usage),
            },
            "software": {
                "grit_flow_version": __version__,
                "implementation_sha256": _implementation_sha256(),
                "python": platform.python_version(),
                "dependencies": {
                    name: _dependency_version(name)
                    for name in ("networkx", "openai", "PyYAML")
                },
            },
            "map_inputs": map_inputs,
            "output_files": {
                "samples": {
                    "filename": samples_output.name,
                    "sha256": _sha256(samples_output),
                    "count": len(result.samples),
                },
                "failures": {
                    "filename": failures_output.name,
                    "sha256": _sha256(failures_output),
                    "count": len(result.failures),
                },
            },
        },
    )
    _write_aflow_test_projection(output, result)
    return result.summary_dict()


def command_evaluate(args: argparse.Namespace) -> int:
    summary = asyncio.run(_evaluate_async(args))
    print(_json(summary))
    return 0


async def _optimize_async(args: argparse.Namespace) -> list[dict[str, Any]]:
    config = load_release_config(args.config)
    samples = _select_samples(config, split="validation")
    workflow_invocations = (
        len(samples)
        * config.optimizer.validation_repeats
        * (config.optimizer.max_rounds + 1)
    )
    if workflow_invocations > 1_000 and not args.allow_large_run:
        maximum_executor_requests = (
            workflow_invocations * config.evaluation.max_llm_calls_per_sample
        )
        raise ValueError(
            "refusing a large optimization with "
            f"{workflow_invocations} workflow invocations (up to "
            f"{maximum_executor_requests} executor requests); pass "
            "--allow-large-run to acknowledge the cost"
        )
    if not getattr(args, "acknowledge_generated_code_risk", False):
        raise ValueError(
            "optimization executes generated Python; run inside an isolated "
            "resource-limited environment and pass --acknowledge-generated-code-risk"
        )
    initial = load_candidate_directory(
        config.initial_workflow_dir, modification="initial executor-only workflow"
    )
    resources = ResourceManager(config.dataset.maps_root)
    store = FileRunStore(config.output_dir, seed=config.optimizer.seed)
    template_manifest = store.prepare_workspace_template(initial, OPERATOR_CATALOG)
    store.prepare_run(
        {
            "schema_version": 2,
            "grit_flow_version": __version__,
            "implementation_sha256": _implementation_sha256(),
            "workspace": {
                "layout": "aflow-shaped-grit-runtime",
                "round_pattern": "round_N",
                "template_manifest": template_manifest,
            },
            "config": {
                "filename": config.source_path.name,
                "sha256": _sha256(config.source_path),
            },
            "validation": {
                "filename": config.dataset.validation_path.name,
                "sha256": _sha256(config.dataset.validation_path),
                "selected_count": len(samples),
                "sampling": config.dataset.validation_sampling,
                "repeats": config.optimizer.validation_repeats,
            },
            "initial_candidate_sha256": initial.sha256,
            "optimizer_model": config.optimizer_llm.model,
            "executor_model": config.executor_llm.model,
            "optimizer_endpoint_sha256": (
                None
                if config.optimizer_llm.base_url is None
                else _text_sha256(config.optimizer_llm.base_url)
            ),
            "executor_endpoint_sha256": (
                None
                if config.executor_llm.base_url is None
                else _text_sha256(config.executor_llm.base_url)
            ),
            "dependencies": {
                name: _dependency_version(name)
                for name in ("networkx", "openai", "PyYAML")
            },
            "map_inputs": _map_input_manifest(resources, samples),
            "python": platform.python_version(),
        }
    )
    optimizer_llm = OpenAIChatClient(config.optimizer_llm)
    executor_llm = OpenAIChatClient(config.executor_llm)

    def usage_snapshot() -> dict[str, Any]:
        return {
            "optimizer": asdict(optimizer_llm.usage),
            "executor": asdict(executor_llm.usage),
        }

    evaluator = InstructOSMEvaluator(
        samples=samples,
        resources=resources,
        llm=executor_llm,
        settings=_settings(config),
    )
    optimizer = GRITFlowOptimizer(
        config=config.optimizer,
        generator=LLMGenerator(
            optimizer_llm, max_attempts=config.generator_attempts
        ),
        reviewer=LLMReviewer(
            optimizer_llm, max_attempts=config.reviewer_attempts
        ),
        evaluator=evaluator,
        store=store,
        operator_descriptions=OPERATOR_DESCRIPTIONS,
        question_type="instruction-driven route planning",
        usage_snapshot=usage_snapshot,
    )
    records = await optimizer.run(initial)
    _write_json(
        store.usage_path,
        {
            "schema_version": 1,
            "aggregate_completed_round_usage": _aggregate_stored_usage(store, records),
            "pricing": {
                "optimizer": {
                    "input_cost_per_million": config.optimizer_llm.input_cost_per_million,
                    "output_cost_per_million": config.optimizer_llm.output_cost_per_million,
                },
                "executor": {
                    "input_cost_per_million": config.executor_llm.input_cost_per_million,
                    "output_cost_per_million": config.executor_llm.output_cost_per_million,
                },
            },
            "note": (
                "cost_usd is zero when rates are not configured; request counts are "
                "attempts and successful_requests are non-empty completions"
            ),
        },
    )
    return [record.to_dict() for record in records]


def command_optimize(args: argparse.Namespace) -> int:
    records = asyncio.run(_optimize_async(args))
    print(_json(records))
    return 0


def _dependency_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def command_doctor(args: argparse.Namespace) -> int:
    checks: dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "supported": sys.version_info >= (3, 11),
        },
        "dependencies": {
            name: _dependency_version(name)
            for name in ("networkx", "openai", "PyYAML")
        },
    }
    ok = checks["python"]["supported"] and all(checks["dependencies"].values())
    if args.config:
        try:
            config = load_release_config(args.config)
            paths = {
                "initial_workflow": (config.initial_workflow_dir, "directory"),
                "maps": (config.dataset.maps_root, "directory"),
                "validation": (config.dataset.validation_path, "file"),
                "test": (config.dataset.test_path, "file"),
            }
            credentials = {
                config.optimizer_llm.api_key_env: bool(
                    os.environ.get(config.optimizer_llm.api_key_env, "").strip()
                ),
                config.executor_llm.api_key_env: bool(
                    os.environ.get(config.executor_llm.api_key_env, "").strip()
                ),
            }
            checks["config"] = {
                "valid": True,
                "path": str(config.source_path),
                "workspace": {
                    "path": str(config.output_dir),
                    "exists": config.output_dir.is_dir(),
                    "created_by": "run.py",
                },
                "paths": {
                    name: {
                        "path": str(path),
                        "kind": kind,
                        "exists": path.is_dir() if kind == "directory" else path.is_file(),
                    }
                    for name, (path, kind) in paths.items()
                },
                "credentials": credentials,
            }
            ok = (
                ok
                and all(item["exists"] for item in checks["config"]["paths"].values())
                and all(credentials.values())
            )
        except ConfigError as exc:
            checks["config"] = {"valid": False, "error": str(exc)}
            ok = False
    checks["ok"] = ok
    print(_json(checks))
    return 0 if ok else 1


def _positive_cli_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.cli",
        description="Reproducible GRIT-Flow optimization for InstructOSM",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="check runtime and data paths")
    doctor.add_argument("--config")
    doctor.set_defaults(function=command_doctor)

    split = subparsers.add_parser("split", help="create the deterministic paper split")
    split.add_argument("--input", required=True)
    split.add_argument("--output-dir", required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--validation-ratio", type=float, default=0.2)
    split.set_defaults(function=command_split)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a fixed workflow")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--workflow", required=True)
    evaluate.add_argument("--split", choices=("validation", "test"), required=True)
    evaluate.add_argument("--limit", type=_positive_cli_int)
    evaluate.add_argument(
        "--allow-full-split",
        action="store_true",
        help="acknowledge evaluation of more than 1,000 samples without --limit",
    )
    evaluate.add_argument(
        "--acknowledge-generated-code-risk",
        action="store_true",
        help="confirm execution inside an isolated, resource-limited environment",
    )
    evaluate.add_argument("--output", default="outputs/evaluation.json")
    evaluate.set_defaults(function=command_evaluate)

    optimize = subparsers.add_parser("optimize", help="run/resume GRIT-Flow search")
    optimize.add_argument("--config", required=True)
    optimize.add_argument(
        "--allow-large-run",
        action="store_true",
        help="acknowledge more than 1,000 validation workflow invocations",
    )
    optimize.add_argument(
        "--acknowledge-generated-code-risk",
        action="store_true",
        help="confirm execution inside an isolated, resource-limited environment",
    )
    optimize.set_defaults(function=command_optimize)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.function(args))
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
