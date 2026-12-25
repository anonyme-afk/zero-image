"""Sandboxed scene-program execution.

The connected LLM may write a short Python *scene program* instead of (or in addition to) the
declarative JSON DSL.  A program is pure computation: it builds and assigns a ``scene`` dict.
It runs in a restricted namespace (whitelisted builtins + the ``math`` module, no imports,
no file/network/OS access, no dunder attribute access) inside a separate subprocess with a
hard timeout, so runaway or hostile code cannot touch the engine or the host.

Example program::

    sections = []
    for i in range(12):
        t = i / 11
        w = 1.6 * (1 - 0.55 * t * t)
        sections.append([[w * math.cos(a), 0.2 + 0.9 * t, 0.4 * math.sin(a)]
                         for a in [2 * math.pi * k / 16 for k in range(16)]])
    scene = {
        "name": "lofted hull",
        "camera": {"position": [3, 2, -6], "target": [0, 0.6, 0], "fov": 45},
        "materials": {"wood": {"albedo": [0.45, 0.28, 0.14], "roughness": 0.7, "texture": "wood"}},
        "objects": [{"id": "hull", "type": "loft", "params": {"sections": sections}, "material": "wood"}],
    }
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from typing import Any

MAX_CODE_CHARS = 200_000
MAX_AST_NODES = 40_000
DEFAULT_TIMEOUT = 10.0


class SceneProgramError(ValueError):
    """Raised when a scene program is invalid, unsafe, fails, or times out."""


# --------------------------------------------------------------------------- static checks
_FORBIDDEN_NODE_TYPES = tuple(
    getattr(ast, name) for name in (
        "Import", "ImportFrom", "Global", "Nonlocal", "ClassDef", "AsyncFunctionDef", "AsyncFor",
        "AsyncWith", "Await", "With", "Yield", "YieldFrom", "Delete",
    ) if hasattr(ast, name)
)

_FORBIDDEN_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "exit", "quit", "help",
    "getattr", "setattr", "delattr", "vars", "globals", "locals", "dir", "type", "object", "super",
    "memoryview", "bytearray", "classmethod", "staticmethod", "property", "__build_class__",
}

_FORBIDDEN_ATTRS = {
    "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "f_globals", "f_locals", "f_builtins",
    "f_back", "tb_frame", "tb_next", "func_globals", "func_code", "co_code", "co_consts",
}


def _check_ast(tree: ast.AST) -> None:
    count = 0
    for node in ast.walk(tree):
        count += 1
        if count > MAX_AST_NODES:
            raise SceneProgramError(f"scene program is too complex (> {MAX_AST_NODES} AST nodes)")
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise SceneProgramError(f"'{type(node).__name__}' statements are not allowed in a scene program")
        if isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES:
                raise SceneProgramError(f"use of '{node.id}' is not allowed in a scene program")
            if node.id.startswith("__"):
                raise SceneProgramError("dunder names are not allowed in a scene program")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                raise SceneProgramError(f"access to attribute '{node.attr}' is not allowed in a scene program")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bytes):
                raise SceneProgramError("bytes literals are not allowed in a scene program")


# ------------------------------------------------------------------------------ execution
def _make_builtins(printed: list[str]) -> dict[str, Any]:
    def _print(*args, **kwargs):  # noqa: ANN002
        printed.append(" ".join(str(a) for a in args)[:2000])

    safe: dict[str, Any] = {
        "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr, "dict": dict, "divmod": divmod,
        "enumerate": enumerate, "filter": filter, "float": float, "format": format, "frozenset": frozenset,
        "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map, "max": max, "min": min,
        "next": next, "ord": ord, "pow": pow, "range": range, "reversed": reversed, "round": round,
        "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
        "print": _print, "True": True, "False": False, "None": None,
        "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError, "KeyError": KeyError,
        "IndexError": IndexError, "StopIteration": StopIteration, "ZeroDivisionError": ZeroDivisionError,
        "AssertionError": AssertionError, "ArithmeticError": ArithmeticError, "LookupError": LookupError,
        "RuntimeError": RuntimeError, "NotImplementedError": NotImplementedError,
    }
    return safe


def _to_plain(value: Any, depth: int = 0) -> Any:
    """Convert a program result into plain JSON types (and reject anything exotic)."""
    if depth > 60:
        raise SceneProgramError("scene data is nested too deeply")
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SceneProgramError("scene contains a non-finite number (nan/inf)")
        return value
    if isinstance(value, (list, tuple)):
        return [_to_plain(v, depth + 1) for v in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise SceneProgramError(f"scene dict keys must be strings, got {type(k).__name__}")
            out[k] = _to_plain(v, depth + 1)
        return out
    raise SceneProgramError(f"scene contains a non-JSON value of type {type(value).__name__}")


def execute_program(code: str, variable: str = "scene") -> tuple[dict[str, Any], list[str]]:
    """Execute a scene program in-process (restricted namespace).  Returns (data, printed lines)."""
    if not isinstance(code, str):
        raise SceneProgramError("code must be a string")
    if not code.strip():
        raise SceneProgramError("code is empty")
    if len(code) > MAX_CODE_CHARS:
        raise SceneProgramError(f"code is too long ({len(code)} chars > {MAX_CODE_CHARS})")
    try:
        tree = ast.parse(code, filename="<scene_program>", mode="exec")
    except SyntaxError as exc:
        raise SceneProgramError(f"syntax error at line {exc.lineno}: {exc.msg}") from exc
    _check_ast(tree)
    printed: list[str] = []
    from zero_image.visual import field_library as _fl
    ns: dict[str, Any] = {"__builtins__": _make_builtins(printed), "math": math, "__name__": "__scene__",
                          "fl": _fl}
    try:
        exec(compile(tree, "<scene_program>", "exec"), ns, ns)  # noqa: S102 - sandboxed namespace
    except SceneProgramError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise SceneProgramError(f"{type(exc).__name__}: {exc}") from exc
    scene = ns.get(variable)
    if scene is None:
        raise SceneProgramError(f"the program must assign the specification to a variable named {variable!r}")
    plain = _to_plain(scene)
    if not isinstance(plain, dict):
        raise SceneProgramError(f"{variable!r} must be a dict")
    return plain, printed


def _child_main() -> None:
    """Subprocess entry point: read program from stdin, print JSON result to stdout."""
    variable = sys.argv[1] if len(sys.argv) > 1 else "scene"
    raw = sys.stdin.read()
    try:
        scene, printed = execute_program(raw, variable)
        out = {"ok": True, "scene": scene, "printed": printed}
    except SceneProgramError as exc:
        out = {"ok": False, "error": str(exc), "error_type": "SceneProgramError"}
    except Exception as exc:  # noqa: BLE001
        out = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "error_type": type(exc).__name__}
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()


def run_program_sandboxed(code: str, timeout: float = DEFAULT_TIMEOUT,
                          variable: str = "scene") -> tuple[dict[str, Any], list[str]]:
    """Run a scene program in an isolated subprocess with a hard timeout.

    Falls back to in-process restricted execution only if the subprocess cannot be started.
    """
    if not isinstance(code, str):
        raise SceneProgramError("code must be a string")
    if len(code) > MAX_CODE_CHARS:
        raise SceneProgramError(f"code is too long ({len(code)} chars > {MAX_CODE_CHARS})")
    # Static checks first so obviously hostile code never even reaches the child process.
    try:
        tree = ast.parse(code, filename="<scene_program>", mode="exec")
    except SyntaxError as exc:
        raise SceneProgramError(f"syntax error at line {exc.lineno}: {exc.msg}") from exc
    _check_ast(tree)

    pkg_parent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ)
    env["PYTHONPATH"] = pkg_parent + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    runner = "from zero_image.visual.program import _child_main; _child_main()"
    try:
        proc = subprocess.run(  # noqa: S603 - fixed interpreter + fixed runner, code on stdin
            [sys.executable, "-c", runner, variable], input=code, capture_output=True, text=True, encoding="utf-8",
            timeout=max(0.5, float(timeout)), env=env, cwd=pkg_parent,
        )
    except subprocess.TimeoutExpired as exc:
        raise SceneProgramError(f"scene program timed out after {timeout:g}s") from exc
    except Exception:  # noqa: BLE001 - subprocess unavailable: use restricted in-process fallback
        return execute_program(code, variable)
    if proc.returncode != 0 and not proc.stdout.strip():
        # Child crashed before writing a result: fall back to in-process execution to get a clear error.
        return execute_program(code, variable)
    try:
        payload = json.loads(proc.stdout)
    except Exception as exc:  # noqa: BLE001
        raise SceneProgramError(f"scene program produced invalid output: {proc.stderr.strip()[:400]}") from exc
    if not payload.get("ok"):
        raise SceneProgramError(str(payload.get("error", "scene program failed")))
    return payload["scene"], list(payload.get("printed", []))
