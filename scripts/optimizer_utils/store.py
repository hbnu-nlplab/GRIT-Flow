from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..models import EvaluationResult, RoundRecord, WorkflowCandidate


_AFLOW_OPERATOR_MODULE = '''\
"""Workspace adapters for capabilities injected into GRIT-Flow workflows.

Generated ``graph.py`` files receive ``llm`` and ``tools`` directly.  These
adapters are a discoverable compatibility surface for workspace inspection and
experimentation; the optimizer does not import this module while evaluating a
candidate.
"""


class Custom:
    def __init__(self, llm):
        self.llm = llm

    async def __call__(self, input, instruction=""):
        return await self.llm.custom(input, instruction=instruction)


class ScEnsemble:
    def __init__(self, llm):
        self.llm = llm

    async def __call__(self, solutions, problem):
        return await self.llm.sc_ensemble(solutions, problem)


class RoutePlan:
    def __init__(self, tools):
        self.tools = tools

    async def __call__(
        self,
        graph_id,
        start_node,
        end_node,
        optimize_by="travel_time",
        avoid_highway=None,
    ):
        return await self.tools.route_plan(
            graph_id,
            start_node,
            end_node,
            optimize_by=optimize_by,
            avoid_highway=avoid_highway,
        )


class POI2Node:
    def __init__(self, tools):
        self.tools = tools

    async def __call__(self, graph_id, name, limit=5):
        return await self.tools.poi2node(graph_id, name, limit=limit)


class Node2POI:
    def __init__(self, tools):
        self.tools = tools

    async def __call__(self, graph_id, node_id, limit=5):
        return await self.tools.node2poi(graph_id, node_id, limit=limit)
'''


class FileRunStore:
    """AFlow-shaped, resumable workspace with atomic round metadata."""

    def __init__(self, root: Path, *, seed: int = 42):
        self.root = Path(root)
        self.rounds_root = self.root
        self.usage_path = self.root / "usage.json"
        self.seed = seed
        if self.root.is_symlink():
            raise ValueError(f"workspace directory symlinks are not allowed: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)

    def round_dir(self, round_id: int) -> Path:
        if round_id < 1:
            raise ValueError("round_id must be positive")
        return self.rounds_root / f"round_{round_id}"

    def prepare_workspace_template(
        self,
        initial: WorkflowCandidate,
        operator_catalog: dict[str, dict[str, str]],
    ) -> dict[str, Any]:
        """Freeze the initial candidate and operator contract under ``template``."""

        template = self.root / "template"
        if template.is_symlink():
            raise ValueError(f"template directory symlinks are not allowed: {template}")
        if template.exists() and not template.is_dir():
            raise ValueError(f"workspace template must be a directory: {template}")
        template.mkdir(parents=True, exist_ok=True)
        operator_json = (
            json.dumps(operator_catalog, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        )
        payloads = {
            "__init__.py": "",
            "graph.py": initial.graph_source,
            "operator.json": operator_json,
            "operator.py": _AFLOW_OPERATOR_MODULE,
            "prompt.py": initial.prompt_source,
        }
        manifest = {
            "schema_version": 1,
            "initial_candidate_sha256": initial.sha256,
            "files": {
                name: {
                    "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                    "size_bytes": len(value.encode("utf-8")),
                }
                for name, value in sorted(payloads.items())
            },
        }
        manifest_path = template / "template_manifest.json"
        if manifest_path.is_symlink():
            raise ValueError(f"template manifest symlinks are not allowed: {manifest_path}")
        if manifest_path.exists() and self._read_json(manifest_path) != manifest:
            raise ValueError(
                "output directory has a different workspace template; choose a new "
                "output_dir or restore the original initial workflow and operators"
            )
        for name, value in payloads.items():
            path = template / name
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f"invalid workspace template entry: {path}")
            if path.exists() and path.read_text(encoding="utf-8") != value:
                raise ValueError(
                    "output directory has a different workspace template; choose a new "
                    "output_dir or restore the original initial workflow and operators"
                )
            if not path.exists():
                self._atomic_text(path, value)
        if not manifest_path.exists():
            self._atomic_json(manifest_path, manifest)
        return manifest

    def prepare_run(self, manifest: dict[str, Any]) -> None:
        """Create a run identity or prove that a resume uses the same inputs."""

        path = self.root / "run_manifest.json"
        if path.exists():
            existing = self._read_json(path)
            if existing != manifest:
                raise ValueError(
                    "output directory belongs to a different run manifest; "
                    "choose a new output_dir or restore the original config and inputs"
                )
            return
        self._atomic_json(path, manifest)

    def save_round(
        self,
        record: RoundRecord,
        candidate: WorkflowCandidate,
        evaluation: EvaluationResult,
        trace: dict[str, Any],
    ) -> None:
        directory = self.round_dir(record.round_id)
        existing = self.list_records()
        if record.round_id != len(existing) + 1:
            raise ValueError(
                f"next round_id must be {len(existing) + 1}, got {record.round_id}"
            )
        if record.round_id == 1 and record.parent_round is not None:
            raise ValueError("round 1 must not have a parent")
        if record.round_id > 1 and record.parent_round not in {
            item.round_id for item in existing
        }:
            raise ValueError(f"invalid parent round: {record.parent_round}")
        if record.candidate_sha256 != candidate.sha256:
            raise ValueError("record candidate hash does not match candidate")
        if record.modification != candidate.modification:
            raise ValueError("record modification does not match candidate")
        if record.score != evaluation.score:
            raise ValueError("record score does not match evaluation")
        if record.metrics != evaluation.metrics:
            raise ValueError("record metrics do not match evaluation")
        if record.sample_count != evaluation.sample_count:
            raise ValueError("record sample count does not match evaluation")
        if (directory / ".complete").exists():
            raise ValueError(f"round {record.round_id} is already complete")
        directory.mkdir(parents=True, exist_ok=True)
        self._atomic_text(directory / "__init__.py", "")
        self._atomic_text(directory / "graph.py", candidate.graph_source)
        self._atomic_text(directory / "prompt.py", candidate.prompt_source)
        self._atomic_json(directory / "candidate.json", candidate.to_dict())
        self._atomic_json(directory / "evaluation.json", evaluation.summary_dict())
        self._atomic_json(directory / "trace.json", trace)
        self._write_jsonl(directory / "failures.jsonl", evaluation.failures)
        self._write_jsonl(directory / "samples.jsonl", evaluation.samples)
        self._atomic_json(directory / "log.json", self.aflow_log(evaluation.samples))
        if record.parent_round is not None:
            self._atomic_json(
                directory / "experience.json", self._aflow_experience(record)
            )
        self._atomic_json(directory / "record.json", record.to_dict())
        completion_files = [
            "__init__.py",
            "candidate.json",
            "evaluation.json",
            "failures.jsonl",
            "graph.py",
            "log.json",
            "prompt.py",
            "record.json",
            "samples.jsonl",
            "trace.json",
        ]
        if record.parent_round is not None:
            completion_files.append("experience.json")
        completed_at_utc = datetime.now(timezone.utc).isoformat()
        self._atomic_json(
            directory / ".complete",
            {
                "schema_version": 2,
                "candidate_sha256": candidate.sha256,
                "completed_at_utc": completed_at_utc,
                "files": {
                    name: {
                        "sha256": self._sha256(directory / name),
                        "size_bytes": (directory / name).stat().st_size,
                    }
                    for name in completion_files
                },
            },
        )
        self._refresh_aflow_indexes(self.list_records())

    def list_records(self) -> list[RoundRecord]:
        records: list[RoundRecord] = []
        for directory in self.rounds_root.glob("round_*"):
            if directory.is_symlink():
                raise ValueError(f"round directory symlinks are not allowed: {directory}")
            if not directory.is_dir() or not (directory / ".complete").is_file():
                continue
            record, _ = self._validate_round(directory)
            records.append(record)
        records.sort(key=lambda record: record.round_id)
        expected_ids = list(range(1, len(records) + 1))
        actual_ids = [record.round_id for record in records]
        if actual_ids != expected_ids:
            raise ValueError(
                f"completed round sequence is not contiguous: {actual_ids}"
            )
        known_ids = set(actual_ids)
        for record in records:
            if record.round_id == 1:
                if record.parent_round is not None:
                    raise ValueError("round 1 must not have a parent")
            elif record.parent_round not in known_ids or record.parent_round >= record.round_id:
                raise ValueError(
                    f"round {record.round_id} has invalid parent {record.parent_round}"
                )
        return records

    def load_candidate(self, round_id: int) -> WorkflowCandidate:
        _, candidate = self._validate_round(self.round_dir(round_id))
        return candidate

    def load_trace(self, round_id: int) -> dict[str, Any]:
        self._validate_round(self.round_dir(round_id))
        return dict(self._read_json(self.round_dir(round_id) / "trace.json"))

    def verify_integrity(self) -> None:
        """Deeply verify hashes and JSONL counts for every completed round."""

        records = self.list_records()
        for directory in self.rounds_root.glob("round_*"):
            if directory.is_dir() and (directory / ".complete").is_file():
                self._validate_round(directory, deep=True)
        results, processed = self._build_aflow_indexes(records)
        if self._read_json(self.root / "results.json") != results:
            raise ValueError("workspace results.json projection is inconsistent")
        if self._read_json(self.root / "processed_experience.json") != processed:
            raise ValueError(
                "workspace processed_experience.json projection is inconsistent"
            )

    def sample_failures(self, round_id: int, count: int) -> tuple[dict[str, Any], ...]:
        if count <= 0:
            return ()
        directory = self.round_dir(round_id)
        self._validate_round(directory)
        completion = self._read_json(directory / ".complete")
        failure_details = completion["files"]["failures.jsonl"]
        failure_path = directory / "failures.jsonl"
        if self._sha256(failure_path) != failure_details["sha256"]:
            raise ValueError(f"stored file hash mismatch in {directory.name}: failures.jsonl")
        rows = self._read_jsonl(failure_path)
        if len(rows) <= count:
            return tuple(rows)
        rng = random.Random(f"{self.seed}:{round_id}:failure-logs")
        return tuple(rng.sample(rows, count))

    def format_experiences(self, parent_round: int) -> str:
        children = [
            record
            for record in self.list_records()
            if record.parent_round == parent_round
        ]
        if not children:
            return "No child-round experience is available for this parent."
        successes = [child for child in children if child.improved]
        failures = [child for child in children if not child.improved]
        lines = [f"Parent round: {parent_round}"]
        if successes:
            lines.append("Successful modifications:")
            lines.extend(
                f"- {child.modification} (score={child.score:.6f})"
                for child in successes
            )
        if failures:
            lines.append("Unsuccessful modifications to avoid repeating:")
            lines.extend(
                f"- {child.modification} (score={child.score:.6f})"
                for child in failures
            )
        return "\n".join(lines)

    def _validate_round(
        self, directory: Path, *, deep: bool = False
    ) -> tuple[RoundRecord, WorkflowCandidate]:
        if directory.is_symlink():
            raise ValueError(f"round directory symlinks are not allowed: {directory}")
        if not directory.is_dir():
            raise ValueError(f"round directory does not exist: {directory}")
        required = [
            ".complete",
            "__init__.py",
            "candidate.json",
            "evaluation.json",
            "failures.jsonl",
            "graph.py",
            "log.json",
            "prompt.py",
            "record.json",
            "samples.jsonl",
            "trace.json",
        ]
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise ValueError(f"completed round {directory.name} is missing {missing}")
        try:
            directory_round = int(directory.name.removeprefix("round_"))
        except ValueError as exc:
            raise ValueError(f"invalid round directory name: {directory.name}") from exc
        record = RoundRecord.from_dict(self._read_json(directory / "record.json"))
        if record.parent_round is not None:
            required.append("experience.json")
            if not (directory / "experience.json").is_file():
                raise ValueError(
                    f"completed round {directory.name} is missing ['experience.json']"
                )
        symlinks = [name for name in required if (directory / name).is_symlink()]
        if symlinks:
            raise ValueError(f"completed round {directory.name} contains symlinks: {symlinks}")
        candidate = WorkflowCandidate.from_dict(
            self._read_json(directory / "candidate.json")
        )
        evaluation = self._read_json(directory / "evaluation.json")
        self._read_json(directory / "trace.json")
        log = self._read_json(directory / "log.json")
        marker_text = (directory / ".complete").read_text(encoding="utf-8").strip()
        try:
            completion = json.loads(marker_text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid completion manifest in {directory.name}"
            ) from exc
        if not isinstance(completion, dict) or completion.get("schema_version") != 2:
            raise ValueError(f"invalid completion manifest in {directory.name}")
        if not isinstance(completion.get("completed_at_utc"), str) or not completion[
            "completed_at_utc"
        ]:
            raise ValueError(f"invalid completion timestamp in {directory.name}")
        marker = str(completion.get("candidate_sha256") or "")
        completed_files = completion.get("files") or {}
        if not isinstance(completed_files, dict):
            raise ValueError(f"invalid completion file manifest in {directory.name}")
        expected_completed_files = set(required) - {".complete"}
        if set(completed_files) != expected_completed_files:
            raise ValueError(
                f"incomplete completion file manifest in {directory.name}"
            )
        for name, details in completed_files.items():
            if name not in required or not isinstance(details, dict):
                raise ValueError(f"invalid completion entry in {directory.name}: {name}")
            path = directory / name
            if path.stat().st_size != int(details.get("size_bytes", -1)):
                raise ValueError(f"stored file size mismatch in {directory.name}: {name}")
            if deep or name not in {"failures.jsonl", "samples.jsonl"}:
                if self._sha256(path) != details.get("sha256"):
                    raise ValueError(f"stored file hash mismatch in {directory.name}: {name}")
        if record.round_id != directory_round:
            raise ValueError(f"round id mismatch in {directory.name}")
        if not marker or marker != candidate.sha256 or marker != record.candidate_sha256:
            raise ValueError(f"candidate hash mismatch in {directory.name}")
        if (directory / "graph.py").read_text(encoding="utf-8") != candidate.graph_source:
            raise ValueError(f"workflow source mismatch in {directory.name}")
        if (directory / "prompt.py").read_text(encoding="utf-8") != candidate.prompt_source:
            raise ValueError(f"prompt source mismatch in {directory.name}")
        if (directory / "__init__.py").read_text(encoding="utf-8"):
            raise ValueError(f"round package marker must be empty in {directory.name}")
        if not isinstance(log, list) or any(
            not isinstance(row, dict)
            or set(row)
            != {
                "question",
                "right_answer",
                "model_output",
                "extracted_output",
                "extract_answer_code",
            }
            for row in log
        ):
            raise ValueError(f"invalid workspace log projection in {directory.name}")
        if record.parent_round is not None and self._read_json(
            directory / "experience.json"
        ) != self._aflow_experience(record):
            raise ValueError(f"invalid workspace experience projection in {directory.name}")
        if record.modification != candidate.modification:
            raise ValueError(f"candidate modification mismatch in {directory.name}")
        if float(evaluation.get("score")) != record.score:
            raise ValueError(f"evaluation score mismatch in {directory.name}")
        if int(evaluation.get("sample_count")) != record.sample_count:
            raise ValueError(f"evaluation sample count mismatch in {directory.name}")
        if deep:
            failure_count = self._count_jsonl(directory / "failures.jsonl")
            sample_count = self._count_jsonl(directory / "samples.jsonl")
            if int(evaluation.get("failure_count")) != failure_count:
                raise ValueError(f"evaluation failure count mismatch in {directory.name}")
            if sample_count != record.sample_count:
                raise ValueError(f"stored sample count mismatch in {directory.name}")
            if len(log) != record.sample_count:
                raise ValueError(f"workspace log count mismatch in {directory.name}")
        return record, candidate

    def _refresh_aflow_indexes(self, records: list[RoundRecord]) -> None:
        results, processed = self._build_aflow_indexes(records)
        self._atomic_json(self.root / "results.json", results)
        self._atomic_json(self.root / "processed_experience.json", processed)

    def _build_aflow_indexes(
        self, records: list[RoundRecord]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        results: list[dict[str, Any]] = []
        processed: dict[str, Any] = {}
        for record in sorted(records, key=lambda item: item.round_id):
            directory = self.round_dir(record.round_id)
            evaluation = self._read_json(directory / "evaluation.json")
            completion = self._read_json(directory / ".complete")
            summaries = evaluation.get("repeat_summaries") or [evaluation]
            for summary in summaries:
                sample_count = int(summary.get("sample_count", record.sample_count))
                total_cost = float(summary.get("cost_usd", 0.0))
                results.append(
                    {
                        "round": record.round_id,
                        "score": float(summary.get("score", record.score)),
                        "avg_cost": (
                            total_cost / sample_count if sample_count else 0.0
                        ),
                        "total_cost": total_cost,
                        "time": completion["completed_at_utc"],
                    }
                )
            if record.parent_round is None:
                continue
            parent_key = str(record.parent_round)
            parent = processed.setdefault(
                parent_key,
                {
                    "score": record.parent_score,
                    "success": {},
                    "failure": {},
                },
            )
            bucket = "success" if record.improved else "failure"
            parent[bucket][str(record.round_id)] = {
                "modification": record.modification,
                "score": record.score,
            }
        return results, processed

    @staticmethod
    def _aflow_experience(record: RoundRecord) -> dict[str, Any]:
        return {
            "father node": record.parent_round,
            "modification": record.modification,
            "before": record.parent_score,
            "after": record.score,
            "succeed": record.improved,
        }

    @staticmethod
    def aflow_log(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for sample in samples:
            prediction = sample.get("prediction")
            model_output = sample.get("model_output", prediction)
            if not isinstance(model_output, str):
                model_output = json.dumps(
                    model_output, ensure_ascii=False, sort_keys=True
                )
            rows.append(
                {
                    "question": sample.get("instruction", ""),
                    "right_answer": sample.get("expected_answer"),
                    "model_output": model_output,
                    "extracted_output": prediction,
                    "extract_answer_code": json.dumps(
                        sample.get("sample_result") or {},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )
        return rows

    @staticmethod
    def _read_json(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    @staticmethod
    def _count_jsonl(path: Path) -> int:
        count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError(f"JSONL row must be an object: {path}")
                    count += 1
        return count

    @staticmethod
    def _atomic_text(path: Path, value: str) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        if path.is_symlink():
            raise ValueError(f"atomic destination path is a symlink: {path}")
        if temporary.is_symlink():
            raise ValueError(f"atomic temporary path is a symlink: {temporary}")
        if temporary.exists() and not temporary.is_file():
            raise ValueError(f"atomic temporary path is not a file: {temporary}")
        temporary.write_text(value, encoding="utf-8")
        temporary.replace(path)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def _atomic_json(cls, path: Path, value: Any) -> None:
        cls._atomic_text(
            path,
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )

    @classmethod
    def _write_jsonl(cls, path: Path, rows: list[dict[str, Any]]) -> None:
        payload = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        )
        cls._atomic_text(path, payload)
