from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any


MAX_DATASET_BYTES = 1024 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 1024 * 1024
MAX_DATASET_ROWS = 1_000_000
REQUIRED_SAMPLE_FIELDS = {"instruction_id", "graph_id", "type", "instruction", "answer"}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.stat().st_size > MAX_DATASET_BYTES:
        raise ValueError(f"dataset exceeds {MAX_DATASET_BYTES} bytes: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            if len(line.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
                raise ValueError(
                    f"dataset line {line_number} exceeds {MAX_JSONL_LINE_BYTES} bytes"
                )
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"dataset line {line_number} must be a JSON object")
            missing = sorted(REQUIRED_SAMPLE_FIELDS - set(row))
            if missing:
                raise ValueError(f"dataset line {line_number} is missing {missing}")
            if not isinstance(row["answer"], dict):
                raise ValueError(f"dataset line {line_number} answer must be an object")
            rows.append(row)
            if len(rows) > MAX_DATASET_ROWS:
                raise ValueError(f"dataset exceeds {MAX_DATASET_ROWS} rows")
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload.encode("utf-8"))
    temporary.replace(path)


def split_samples(
    samples: Iterable[dict[str, Any]],
    *,
    validation_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reproduce the paper split: shuffle within every graph/task stratum."""

    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between zero and one")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[(str(sample["graph_id"]), str(sample["type"]))].append(dict(sample))

    rng = random.Random(seed)
    validation: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for _, items in sorted(grouped.items()):
        ordered = sorted(items, key=lambda row: str(row["instruction_id"]))
        rng.shuffle(ordered)
        validation_count = max(1, int(round(len(ordered) * validation_ratio)))
        validation.extend(ordered[:validation_count])
        test.extend(ordered[validation_count:])

    key = lambda row: str(row["instruction_id"])
    return sorted(validation, key=key), sorted(test, key=key)


def validate_split(
    validation: Iterable[dict[str, Any]],
    test: Iterable[dict[str, Any]],
    *,
    expected_per_group: tuple[int, int] | None = None,
) -> dict[str, Any]:
    validation = list(validation)
    test = list(test)
    validation_ids = [str(row["instruction_id"]) for row in validation]
    test_ids = [str(row["instruction_id"]) for row in test]
    validation_groups = Counter((str(row["graph_id"]), str(row["type"])) for row in validation)
    test_groups = Counter((str(row["graph_id"]), str(row["type"])) for row in test)
    overlap = set(validation_ids) & set(test_ids)
    duplicate_validation = len(validation_ids) - len(set(validation_ids))
    duplicate_test = len(test_ids) - len(set(test_ids))
    expected_ok = True
    if expected_per_group is not None:
        validation_expected, test_expected = expected_per_group
        all_groups = set(validation_groups) | set(test_groups)
        expected_ok = all(
            validation_groups[group] == validation_expected
            and test_groups[group] == test_expected
            for group in all_groups
        )
    return {
        "validation_count": len(validation),
        "test_count": len(test),
        "overlap_count": len(overlap),
        "duplicate_validation_ids": duplicate_validation,
        "duplicate_test_ids": duplicate_test,
        "group_count": len(set(validation_groups) | set(test_groups)),
        "expected_group_counts_match": expected_ok,
        "valid": not overlap
        and duplicate_validation == 0
        and duplicate_test == 0
        and expected_ok,
    }
