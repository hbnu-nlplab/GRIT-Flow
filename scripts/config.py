from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from .models import OptimizationConfig


MAX_CONFIG_BYTES = 1024 * 1024


class ConfigError(ValueError):
    pass


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects ambiguous duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found an unhashable mapping key",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(slots=True, frozen=True)
class LLMSettings:
    role: str
    model: str
    api_key_env: str
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    request_timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.request_timeout_seconds)
            or self.request_timeout_seconds <= 0
        ):
            raise ValueError("request_timeout_seconds must be finite and positive")

    def api_key(self) -> str:
        value = os.environ.get(self.api_key_env, "").strip()
        if not value:
            raise ConfigError(
                f"missing {self.role} API key: set environment variable {self.api_key_env}"
            )
        return value


@dataclass(slots=True, frozen=True)
class DatasetSettings:
    data_root: Path
    splits_root: Path
    validation_path: Path
    test_path: Path
    validation_limit: int | None = None
    validation_sampling: str = "full"

    @property
    def maps_root(self) -> Path:
        return self.data_root / "maps"

    @property
    def instructions_path(self) -> Path:
        return self.data_root / "instructions" / "all_instruction_samples.jsonl"


@dataclass(slots=True, frozen=True)
class EvaluationConfig:
    concurrency: int = 20
    timeout_seconds: float = 120.0
    retries: int = 2
    max_llm_calls_per_sample: int = 8
    max_prompt_chars: int = 100_000
    max_prediction_chars: int = 2_000_000


@dataclass(slots=True, frozen=True)
class ReleaseConfig:
    source_path: Path
    output_dir: Path
    initial_workflow_dir: Path
    optimizer: OptimizationConfig
    optimizer_llm: LLMSettings
    executor_llm: LLMSettings
    dataset: DatasetSettings
    evaluation: EvaluationConfig
    generator_attempts: int = 3
    reviewer_attempts: int = 2


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{field} must be a mapping")
    return dict(value)


def _reject_unknown(values: dict[str, Any], allowed: set[str], field: str) -> None:
    unknown = sorted(str(key) for key in values if key not in allowed)
    if unknown:
        raise ConfigError(f"unknown {field} field(s): {unknown}")


def _resolve_path(base: Path, value: Any, field: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ConfigError(f"{field} must be a non-empty path")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _optional_positive_int(
    value: Any, field: str, *, maximum: int = 10_000_000
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{field} must be a positive integer or null")
    parsed = value
    if not 1 <= parsed <= maximum:
        raise ConfigError(f"{field} must be a positive integer or null")
    return parsed


def _integer(value: Any, field: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{field} must be an integer")
    if not minimum <= value <= maximum:
        raise ConfigError(f"{field} must be in [{minimum}, {maximum}]")
    return value


def _finite_float(
    value: Any, field: str, *, minimum: float, maximum: float
) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"{field} must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{field} must be a finite number") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ConfigError(f"{field} must be in [{minimum}, {maximum}]")
    return parsed


def _strict_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{field} must be a YAML boolean")
    return value


def _llm_settings(raw: Any, *, role: str) -> LLMSettings:
    values = _mapping(raw, f"llm.{role}")
    forbidden = sorted(
        key
        for key in values
        if re.sub(r"[^a-z]", "", str(key).casefold())
        in {"apikey", "authorization", "password", "secret", "token"}
    )
    if forbidden:
        raise ConfigError(
            f"llm.{role} contains plaintext credential field(s) {forbidden}; "
            "use api_key_env instead"
        )
    _reject_unknown(
        values,
        {
            "model",
            "api_key_env",
            "base_url",
            "temperature",
            "max_tokens",
            "input_cost_per_million",
            "output_cost_per_million",
            "request_timeout_seconds",
        },
        f"llm.{role}",
    )
    env_prefix = f"GRIT_FLOW_{role.upper()}"
    model = os.environ.get(
        f"{env_prefix}_MODEL", str(values.get("model") or "")
    ).strip()
    if not model or len(model) > 512:
        raise ConfigError(f"llm.{role}.model is required")
    api_key_env = str(
        values.get("api_key_env") or f"GRIT_FLOW_{role.upper()}_API_KEY"
    ).strip()
    expected_api_key_env = f"GRIT_FLOW_{role.upper()}_API_KEY"
    if api_key_env != expected_api_key_env:
        raise ConfigError(
            f"llm.{role}.api_key_env must be {expected_api_key_env}"
        )
    configured_base_url = str(values.get("base_url") or "").strip() or None
    base_url = (
        os.environ.get(f"{env_prefix}_BASE_URL", configured_base_url or "").strip()
        or None
    )
    if base_url:
        parsed_url = urlsplit(base_url)
        if parsed_url.username or parsed_url.password:
            raise ConfigError(f"llm.{role}.base_url must not contain credentials")
        if (
            parsed_url.scheme not in {"http", "https"}
            or not parsed_url.netloc
            or parsed_url.hostname is None
        ):
            raise ConfigError(f"llm.{role}.base_url must be an http(s) URL")
        if parsed_url.scheme == "http" and parsed_url.hostname not in {
            "127.0.0.1",
            "::1",
            "localhost",
        }:
            raise ConfigError(
                f"llm.{role}.base_url must use HTTPS except for loopback endpoints"
            )
        if parsed_url.query or parsed_url.fragment:
            raise ConfigError(f"llm.{role}.base_url must not contain a query or fragment")
    temperature = _finite_float(
        values.get("temperature", 0.0),
        f"llm.{role}.temperature",
        minimum=0.0,
        maximum=2.0,
    )
    max_tokens = _optional_positive_int(
        values.get("max_tokens"), f"llm.{role}.max_tokens"
    )
    input_rate = values.get("input_cost_per_million")
    output_rate = values.get("output_cost_per_million")
    for name, rate in (
        ("input_cost_per_million", input_rate),
        ("output_cost_per_million", output_rate),
    ):
        if rate is not None:
            _finite_float(
                rate,
                f"llm.{role}.{name}",
                minimum=0.0,
                maximum=1_000_000.0,
            )
    request_timeout_seconds = _finite_float(
        values.get("request_timeout_seconds", 120.0),
        f"llm.{role}.request_timeout_seconds",
        minimum=0.1,
        maximum=3_600.0,
    )
    return LLMSettings(
        role=role,
        model=model,
        api_key_env=api_key_env,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        input_cost_per_million=None if input_rate is None else float(input_rate),
        output_cost_per_million=None if output_rate is None else float(output_rate),
        request_timeout_seconds=request_timeout_seconds,
    )


def load_release_config(path: Path | str) -> ReleaseConfig:
    source_path = Path(path).expanduser().resolve()
    try:
        if source_path.stat().st_size > MAX_CONFIG_BYTES:
            raise ConfigError(
                f"config exceeds {MAX_CONFIG_BYTES} bytes: {source_path}"
            )
        loaded = yaml.load(
            source_path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader
        )
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot load config {source_path}: {exc}") from exc
    raw = _mapping(loaded, "config")
    _reject_unknown(
        raw,
        {
            "version",
            "run",
            "optimizer",
            "llm",
            "dataset",
            "evaluation",
            "workflow",
            "roles",
        },
        "top-level config",
    )
    if type(raw.get("version")) is not int or raw.get("version") != 1:
        raise ConfigError("config version must be 1")
    base = source_path.parent

    run = _mapping(raw.get("run"), "run")
    _reject_unknown(run, {"output_dir"}, "run")
    output_dir = _resolve_path(
        base,
        run.get("output_dir", "workspace/InstructOSM/workflows"),
        "run.output_dir",
    )

    optimizer_raw = _mapping(raw.get("optimizer"), "optimizer")
    _reject_unknown(
        optimizer_raw,
        {
            "max_rounds",
            "inner_turns",
            "score_threshold",
            "top_k",
            "selection_alpha",
            "uniform_mix",
            "validation_repeats",
            "failure_log_samples",
            "generator_only",
            "seed",
        },
        "optimizer",
    )
    try:
        optimizer = OptimizationConfig(
            max_rounds=_integer(
                optimizer_raw.get("max_rounds", 20),
                "optimizer.max_rounds",
                minimum=1,
                maximum=100,
            ),
            inner_turns=_integer(
                optimizer_raw.get("inner_turns", 3),
                "optimizer.inner_turns",
                minimum=1,
                maximum=20,
            ),
            score_threshold=_finite_float(
                optimizer_raw.get("score_threshold", 0.5),
                "optimizer.score_threshold",
                minimum=0.0,
                maximum=1.0,
            ),
            top_k=_integer(
                optimizer_raw.get("top_k", 4),
                "optimizer.top_k",
                minimum=1,
                maximum=1_000,
            ),
            selection_alpha=_finite_float(
                optimizer_raw.get("selection_alpha", 0.2),
                "optimizer.selection_alpha",
                minimum=0.0,
                maximum=1_000.0,
            ),
            uniform_mix=_finite_float(
                optimizer_raw.get("uniform_mix", 0.3),
                "optimizer.uniform_mix",
                minimum=0.0,
                maximum=1.0,
            ),
            validation_repeats=_integer(
                optimizer_raw.get("validation_repeats", 1),
                "optimizer.validation_repeats",
                minimum=1,
                maximum=100,
            ),
            failure_log_samples=_integer(
                optimizer_raw.get("failure_log_samples", 3),
                "optimizer.failure_log_samples",
                minimum=0,
                maximum=10_000,
            ),
            generator_only=_strict_bool(
                optimizer_raw.get("generator_only", False),
                "optimizer.generator_only",
            ),
            seed=_integer(
                optimizer_raw.get("seed", 42),
                "optimizer.seed",
                minimum=-(2**63),
                maximum=2**63 - 1,
            ),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid optimizer configuration: {exc}") from exc

    llm = _mapping(raw.get("llm"), "llm")
    _reject_unknown(llm, {"optimizer", "executor"}, "llm")
    optimizer_llm = _llm_settings(llm.get("optimizer"), role="optimizer")
    executor_llm = _llm_settings(llm.get("executor"), role="executor")

    dataset = _mapping(raw.get("dataset"), "dataset")
    _reject_unknown(
        dataset,
        {
            "data_root",
            "splits_root",
            "validation_path",
            "test_path",
            "validation_limit",
            "validation_sampling",
        },
        "dataset",
    )
    configured_data_root = dataset.get("data_root", "data/InstructOSM")
    configured_splits_root = dataset.get("splits_root", "data")
    data_root = _resolve_path(
        base,
        os.environ.get("GRIT_FLOW_DATA_ROOT", configured_data_root),
        "dataset.data_root",
    )
    splits_root = _resolve_path(
        base,
        os.environ.get("GRIT_FLOW_SPLITS_ROOT", configured_splits_root),
        "dataset.splits_root",
    )
    validation_path = _resolve_path(
        base,
        dataset.get("validation_path", splits_root / "validation.jsonl"),
        "dataset.validation_path",
    )
    test_path = _resolve_path(
        base,
        dataset.get("test_path", splits_root / "test.jsonl"),
        "dataset.test_path",
    )
    validation_sampling = str(dataset.get("validation_sampling", "full"))
    if validation_sampling not in {"full", "prefix"}:
        raise ConfigError("dataset.validation_sampling must be 'full' or 'prefix'")
    validation_limit = _optional_positive_int(
        dataset.get("validation_limit"), "dataset.validation_limit"
    )
    if validation_sampling == "full" and validation_limit is not None:
        raise ConfigError(
            "dataset.validation_limit must be null when validation_sampling is 'full'"
        )
    if validation_sampling == "prefix" and validation_limit is None:
        raise ConfigError(
            "dataset.validation_limit is required when validation_sampling is 'prefix'"
        )
    dataset_settings = DatasetSettings(
        data_root=data_root,
        splits_root=splits_root,
        validation_path=validation_path,
        test_path=test_path,
        validation_limit=validation_limit,
        validation_sampling=validation_sampling,
    )

    evaluation_raw = _mapping(raw.get("evaluation"), "evaluation")
    _reject_unknown(
        evaluation_raw,
        {
            "concurrency",
            "timeout_seconds",
            "retries",
            "max_llm_calls_per_sample",
            "max_prompt_chars",
            "max_prediction_chars",
        },
        "evaluation",
    )
    evaluation = EvaluationConfig(
        concurrency=_integer(
            evaluation_raw.get("concurrency", 20),
            "evaluation.concurrency",
            minimum=1,
            maximum=512,
        ),
        timeout_seconds=_finite_float(
            evaluation_raw.get("timeout_seconds", 120.0),
            "evaluation.timeout_seconds",
            minimum=0.1,
            maximum=3_600.0,
        ),
        retries=_integer(
            evaluation_raw.get("retries", 2),
            "evaluation.retries",
            minimum=0,
            maximum=10,
        ),
        max_llm_calls_per_sample=_integer(
            evaluation_raw.get("max_llm_calls_per_sample", 8),
            "evaluation.max_llm_calls_per_sample",
            minimum=1,
            maximum=64,
        ),
        max_prompt_chars=_integer(
            evaluation_raw.get("max_prompt_chars", 100_000),
            "evaluation.max_prompt_chars",
            minimum=1,
            maximum=2_000_000,
        ),
        max_prediction_chars=_integer(
            evaluation_raw.get("max_prediction_chars", 2_000_000),
            "evaluation.max_prediction_chars",
            minimum=1,
            maximum=10_000_000,
        ),
    )

    workflow = _mapping(raw.get("workflow"), "workflow")
    _reject_unknown(workflow, {"initial_dir"}, "workflow")
    initial_workflow_dir = _resolve_path(
        base,
        workflow.get("initial_dir", "workspace/InstructOSM/workflows/round_1"),
        "workflow.initial_dir",
    )
    roles = _mapping(raw.get("roles"), "roles")
    _reject_unknown(roles, {"generator_attempts", "reviewer_attempts"}, "roles")
    generator_attempts = _integer(
        roles.get("generator_attempts", 3),
        "roles.generator_attempts",
        minimum=1,
        maximum=20,
    )
    reviewer_attempts = _integer(
        roles.get("reviewer_attempts", 2),
        "roles.reviewer_attempts",
        minimum=1,
        maximum=20,
    )

    return ReleaseConfig(
        source_path=source_path,
        output_dir=output_dir,
        initial_workflow_dir=initial_workflow_dir,
        optimizer=optimizer,
        optimizer_llm=optimizer_llm,
        executor_llm=executor_llm,
        dataset=dataset_settings,
        evaluation=evaluation,
        generator_attempts=generator_attempts,
        reviewer_attempts=reviewer_attempts,
    )
