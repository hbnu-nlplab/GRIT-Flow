from __future__ import annotations

import ast
import builtins
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .models import WorkflowCandidate


DEFAULT_ALLOWED_IMPORTS = {
    "json",
    "math",
    "re",
}
BLOCKED_CALLS = {
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "dir",
    "eval",
    "exec",
    "getattr",
    "globals",
    "help",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
}
BLOCKED_ATTRIBUTES = {
    "ag_await",
    "ag_code",
    "ag_frame",
    "ag_running",
    "api_key",
    "client",
    "cr_await",
    "cr_code",
    "cr_frame",
    "cr_origin",
    "cr_running",
    "cr_suspended",
    "environ",
    "f_back",
    "f_builtins",
    "f_code",
    "f_globals",
    "f_lasti",
    "f_lineno",
    "f_locals",
    "f_trace",
    "f_trace_lines",
    "f_trace_opcodes",
    "format",
    "format_map",
    "gi_code",
    "gi_frame",
    "gi_running",
    "gi_suspended",
    "gi_yieldfrom",
    "maps_root",
    "mro",
    "read_bytes",
    "read_text",
    "request",
    "response",
    "resources",
    "settings",
    "headers",
    "body",
    "tb_frame",
    "tb_lasti",
    "tb_lineno",
    "tb_next",
    "write_bytes",
    "write_text",
}

SAFE_BUILTIN_NAMES = {
    "Exception",
    "KeyError",
    "RuntimeError",
    "TypeError",
    "ValueError",
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "filter",
    "float",
    "int",
    "isinstance",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "range",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "staticmethod",
    "str",
    "sum",
    "tuple",
    "zip",
}


class CandidateValidationError(ValueError):
    pass


class _CapabilityModule:
    __slots__ = ("_exports",)

    def __init__(self, exports: dict[str, Any]):
        object.__setattr__(self, "_exports", exports)

    def __getattribute__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        exports = object.__getattribute__(self, "_exports")
        try:
            return exports[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


SAFE_MODULE_EXPORTS = {
    "json": {
        "JSONDecodeError": json.JSONDecodeError,
        "dumps": json.dumps,
        "loads": json.loads,
    },
    "math": {
        name: getattr(math, name)
        for name in (
            "acos",
            "asin",
            "atan",
            "ceil",
            "cos",
            "e",
            "exp",
            "fabs",
            "floor",
            "inf",
            "isfinite",
            "isinf",
            "isnan",
            "log",
            "pi",
            "radians",
            "sin",
            "sqrt",
            "tan",
        )
    },
    "re": {
        name: getattr(re, name)
        for name in (
            "ASCII",
            "DOTALL",
            "IGNORECASE",
            "MULTILINE",
            "compile",
            "escape",
            "findall",
            "finditer",
            "fullmatch",
            "match",
            "search",
            "split",
            "sub",
            "subn",
        )
    },
}
SAFE_MODULES = {
    name: _CapabilityModule(exports)
    for name, exports in SAFE_MODULE_EXPORTS.items()
}


def validate_candidate(
    candidate: WorkflowCandidate,
    *,
    allowed_imports: set[str] | None = None,
) -> None:
    if (
        len(candidate.graph_source) > 1_000_000
        or len(candidate.prompt_source) > 1_000_000
    ):
        raise CandidateValidationError(
            "workflow and prompt sources are limited to 1,000,000 characters each"
        )
    allowed = DEFAULT_ALLOWED_IMPORTS if allowed_imports is None else allowed_imports
    try:
        graph_tree = ast.parse(candidate.graph_source, filename="graph.py")
        prompt_tree = ast.parse(candidate.prompt_source, filename="prompt.py")
    except SyntaxError as exc:
        raise CandidateValidationError(str(exc)) from exc
    if sum(1 for _ in ast.walk(graph_tree)) > 10_000:
        raise CandidateValidationError("workflow syntax tree exceeds 10,000 nodes")
    if sum(1 for _ in ast.walk(prompt_tree)) > 10_000:
        raise CandidateValidationError("prompt syntax tree exceeds 10,000 nodes")

    workflow_classes = [
        node
        for node in graph_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Workflow"
    ]
    if len(workflow_classes) != 1:
        raise CandidateValidationError("graph source must define exactly one Workflow class")
    methods = [
        node
        for node in workflow_classes[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    method_names = [node.name for node in methods]
    if len(method_names) != len(set(method_names)):
        raise CandidateValidationError("workflow method names must be unique")
    init_methods = [node for node in methods if node.name == "__init__"]
    if len(init_methods) != 1 or not isinstance(init_methods[0], ast.FunctionDef):
        raise CandidateValidationError(
            "Workflow must define one synchronous __init__(self, llm, tools, prompts)"
        )
    call_methods = [node for node in methods if node.name == "__call__"]
    if len(call_methods) != 1 or not isinstance(call_methods[0], ast.AsyncFunctionDef):
        raise CandidateValidationError("Workflow must define async __call__")
    _validate_method_signature(
        init_methods[0],
        expected_names=("self", "llm", "tools", "prompts"),
        label="Workflow.__init__",
    )
    _validate_constructor_body(init_methods[0])
    _validate_method_signature(
        call_methods[0],
        expected_names=("self", "problem"),
        label="Workflow.__call__",
    )

    for node in graph_tree.body:
        is_docstring = (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        if isinstance(node, ast.ClassDef) and node.name != "Workflow":
            raise CandidateValidationError("workflow source may only define Workflow")
        if not isinstance(node, (ast.Import, ast.ClassDef)) and not is_docstring:
            raise CandidateValidationError(
                "workflow top level may only contain imports, classes, and a docstring"
            )

    if (
        workflow_classes[0].bases
        or workflow_classes[0].keywords
        or workflow_classes[0].decorator_list
    ):
        raise CandidateValidationError("Workflow inheritance and class decorators are not allowed")

    for node in workflow_classes[0].body:
        is_docstring = (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        is_literal_assignment = (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and all(isinstance(target, ast.Name) for target in node.targets)
        )
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not (
            is_docstring or is_literal_assignment
        ):
            raise CandidateValidationError(
                "Workflow class body may only contain methods and literal constants"
            )
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_") and node.name not in {"__init__", "__call__"}:
                raise CandidateValidationError(
                    f"private or dunder workflow method is not allowed: {node.name}"
                )
            if node.decorator_list:
                raise CandidateValidationError("workflow method decorators are not allowed")
            if node.args.defaults or any(
                default is not None for default in node.args.kw_defaults
            ):
                raise CandidateValidationError("workflow method defaults are not allowed")
            arguments = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            if node.args.vararg is not None:
                arguments.append(node.args.vararg)
            if node.args.kwarg is not None:
                arguments.append(node.args.kwarg)
            for annotation in [
                *(argument.annotation for argument in arguments),
                node.returns,
            ]:
                if annotation is not None and not _safe_annotation(annotation):
                    raise CandidateValidationError(
                        "workflow annotations may only use simple built-in types"
                    )

    _reject_recursive_methods(workflow_classes[0])
    _validate_resource_shape(graph_tree)

    top_level_import_ids = {
        id(node) for node in graph_tree.body if isinstance(node, ast.Import)
    }
    import_aliases = {
        alias.asname or alias.name: alias.name
        for node in graph_tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    for node in ast.walk(graph_tree):
        if isinstance(node, ast.Import):
            if id(node) not in top_level_import_ids:
                raise CandidateValidationError("workflow imports must be top-level")
            if any("." in alias.name or alias.name.startswith("_") for alias in node.names):
                raise CandidateValidationError("workflow imports must name public root modules")
            roots = {alias.name for alias in node.names}
            rejected = roots - allowed
            if rejected:
                raise CandidateValidationError(
                    f"workflow imports are not allowed: {sorted(rejected)}"
                )
        elif isinstance(node, ast.ImportFrom):
            raise CandidateValidationError("from-import statements are not allowed")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_CALLS:
                raise CandidateValidationError(f"blocked call in workflow: {node.func.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise CandidateValidationError(
                    f"private or dunder attribute access is not allowed: {node.attr}"
                )
            if node.attr in BLOCKED_ATTRIBUTES:
                raise CandidateValidationError(
                    f"sensitive attribute access is not allowed: {node.attr}"
                )
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in import_aliases
                and node.attr not in SAFE_MODULE_EXPORTS[import_aliases[node.value.id]]
            ):
                raise CandidateValidationError(
                    f"module attribute is not allowed: {node.value.id}.{node.attr}"
                )
        elif isinstance(node, ast.Name) and node.id.startswith("_"):
            raise CandidateValidationError(
                f"private or dunder name access is not allowed: {node.id}"
            )
        elif isinstance(node, ast.While):
            raise CandidateValidationError("while loops are not allowed in workflows")

    for method in methods:
        for descendant in ast.walk(method):
            if descendant is method:
                continue
            if isinstance(
                descendant,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                raise CandidateValidationError(
                    "nested functions and classes are not allowed"
                )

    for node in prompt_tree.body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if (
            isinstance(node, ast.Assign)
            and all(isinstance(target, ast.Name) for target in node.targets)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        raise CandidateValidationError(
            "prompt source must use unannotated assignments to literal strings"
        )


def _validate_method_signature(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    expected_names: tuple[str, ...],
    label: str,
) -> None:
    arguments = node.args
    names = tuple(argument.arg for argument in arguments.args)
    if (
        names != expected_names
        or arguments.posonlyargs
        or arguments.kwonlyargs
        or arguments.vararg is not None
        or arguments.kwarg is not None
    ):
        expected = ", ".join(expected_names)
        raise CandidateValidationError(f"{label} must have signature ({expected})")


def _validate_constructor_body(node: ast.FunctionDef) -> None:
    parameters = {argument.arg for argument in node.args.args[1:]}
    for statement in node.body:
        if (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            continue
        if not (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Attribute)
            and isinstance(statement.targets[0].value, ast.Name)
            and statement.targets[0].value.id == "self"
            and not statement.targets[0].attr.startswith("_")
            and isinstance(statement.value, ast.Name)
            and statement.value.id in parameters
        ):
            raise CandidateValidationError(
                "Workflow.__init__ may only assign injected parameters to public self attributes"
            )


def _reject_recursive_methods(workflow_class: ast.ClassDef) -> None:
    methods = {
        node.name: node
        for node in workflow_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    edges: dict[str, set[str]] = {name: set() for name in methods}
    for name, method in methods.items():
        for node in ast.walk(method):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "self"
                and node.func.attr in methods
            ):
                edges[name].add(node.func.attr)

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visiting:
            raise CandidateValidationError("recursive workflow method calls are not allowed")
        if name in visited:
            return
        visiting.add(name)
        for target in edges[name]:
            visit(target)
        visiting.remove(name)
        visited.add(name)

    for method_name in methods:
        visit(method_name)


def _validate_resource_shape(graph_tree: ast.Module) -> None:
    """Reject obvious event-loop and memory exhaustion shapes.

    This is defense in depth only; generated code still requires OS-level
    isolation.
    """

    parents = {
        child: parent
        for parent in ast.walk(graph_tree)
        for child in ast.iter_child_nodes(parent)
    }
    loop_nodes = (
        ast.For,
        ast.AsyncFor,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
    )
    for node in ast.walk(graph_tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            raise CandidateValidationError("power expressions are not allowed")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            sequence_side = None
            multiplier_side = None
            if isinstance(node.left, (ast.List, ast.Tuple, ast.Constant)):
                sequence_side, multiplier_side = node.left, node.right
            elif isinstance(node.right, (ast.List, ast.Tuple, ast.Constant)):
                sequence_side, multiplier_side = node.right, node.left
            is_repeated_sequence = (
                isinstance(sequence_side, ast.Constant)
                and isinstance(sequence_side.value, (str, bytes))
            ) or isinstance(sequence_side, (ast.List, ast.Tuple))
            if is_repeated_sequence:
                if not (
                    isinstance(multiplier_side, ast.Constant)
                    and isinstance(multiplier_side.value, int)
                    and 0 <= multiplier_side.value <= 100_000
                ):
                    raise CandidateValidationError(
                        "sequence repetition requires a literal multiplier up to 100,000"
                    )
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and abs(node.value) > 10_000_000
        ):
            raise CandidateValidationError("integer literals are limited to 10,000,000")
        if isinstance(node, (ast.List, ast.Set, ast.Tuple)) and len(node.elts) > 10_000:
            raise CandidateValidationError("collection literals are limited to 10,000 items")
        if isinstance(node, ast.Dict) and len(node.keys) > 10_000:
            raise CandidateValidationError("dictionary literals are limited to 10,000 items")
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if len(node.generators) != 1:
                raise CandidateValidationError("nested comprehension generators are not allowed")
        if isinstance(node, loop_nodes):
            ancestor = parents.get(node)
            while ancestor is not None:
                if isinstance(ancestor, loop_nodes):
                    raise CandidateValidationError("nested loops are not allowed")
                ancestor = parents.get(ancestor)
        if isinstance(node, ast.Lambda):
            keyword = parents.get(node)
            call = parents.get(keyword) if isinstance(keyword, ast.keyword) else None
            allowed_key_lambda = (
                isinstance(keyword, ast.keyword)
                and keyword.arg == "key"
                and isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id in {"max", "min", "sorted"}
                and not node.args.defaults
                and not any(node.args.kw_defaults)
            )
            if not allowed_key_lambda:
                raise CandidateValidationError(
                    "lambdas are allowed only as key functions for min, max, or sorted"
                )


def _safe_annotation(node: ast.AST) -> bool:
    safe_names = {"bool", "dict", "float", "int", "list", "set", "str", "tuple"}
    if isinstance(node, ast.Name):
        return node.id in safe_names
    if isinstance(node, ast.Constant):
        return node.value is None or isinstance(node.value, str)
    if isinstance(node, ast.Subscript):
        return _safe_annotation(node.value) and _safe_annotation(node.slice)
    if isinstance(node, ast.Tuple):
        return all(_safe_annotation(element) for element in node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _safe_annotation(node.left) and _safe_annotation(node.right)
    return False


def _safe_builtins(allowed_imports: set[str]) -> dict[str, Any]:
    def safe_import(
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        root = name.split(".", 1)[0]
        if level or root not in allowed_imports:
            raise ImportError(f"workflow import is not allowed: {name}")
        return SAFE_MODULES[root]

    def safe_range(*args: int) -> range:
        result = builtins.range(*args)
        if len(result) > 100_000:
            raise ValueError("workflow range exceeds 100,000 items")
        return result

    safe = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}
    safe["__build_class__"] = builtins.__build_class__
    safe["__import__"] = safe_import
    safe["range"] = safe_range
    return safe


class WorkflowLoader:
    """Load a validated workflow from source without package-relative imports.

    The workflow still executes generated Python. Run optimization only inside
    an isolated environment and with a trusted model/provider.
    """

    def __init__(self, llm: Any, tools: Any):
        self.llm = llm
        self.tools = tools

    def load(self, candidate: WorkflowCandidate) -> Any:
        validate_candidate(candidate)
        prompt_namespace: dict[str, Any] = {
            "__builtins__": {},
            "__name__": "grit_flow_prompts",
        }
        exec(compile(candidate.prompt_source, "prompt.py", "exec"), prompt_namespace)
        prompts = SimpleNamespace(
            **{
                name: value
                for name, value in prompt_namespace.items()
                if name.isupper() and isinstance(value, str)
            }
        )
        graph_namespace: dict[str, Any] = {
            "__builtins__": _safe_builtins(DEFAULT_ALLOWED_IMPORTS),
            "__name__": "grit_flow_workflow",
        }
        exec(compile(candidate.graph_source, "graph.py", "exec"), graph_namespace)
        workflow_class = graph_namespace["Workflow"]
        try:
            return workflow_class(llm=self.llm, tools=self.tools, prompts=prompts)
        except TypeError as exc:
            raise CandidateValidationError(
                "Workflow.__init__ must accept keyword arguments llm, tools, and prompts"
            ) from exc


def load_candidate_directory(
    directory: Path | str, *, modification: str | None = None
) -> WorkflowCandidate:
    directory = Path(directory)
    canonical = (directory / "graph.py", directory / "prompt.py")
    legacy = (directory / "workflow.py", directory / "prompts.py")
    if all(path.is_file() for path in canonical):
        graph_path, prompt_path = canonical
    elif all(path.is_file() for path in legacy):
        graph_path, prompt_path = legacy
    else:
        raise CandidateValidationError(
            f"{directory} must contain graph.py/prompt.py (legacy "
            "workflow.py/prompts.py is also accepted as a complete pair)"
        )
    candidate = WorkflowCandidate(
        graph_source=graph_path.read_text(encoding="utf-8"),
        prompt_source=prompt_path.read_text(encoding="utf-8"),
        modification=modification or f"loaded from {directory.name}",
        metadata={"source_directory_name": directory.name},
    )
    validate_candidate(candidate)
    return candidate
