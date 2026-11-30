"""Static pre-flight checks on generated code (defence in depth).

The Docker sandbox is the real security boundary (no network, read-only root,
dropped capabilities, resource limits). This AST scan rejects obviously unsafe
or contract-violating code *before* it reaches the container and gives the
debugging loop a precise reason it can fix.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

BLOCKED_MODULES = {
    "subprocess", "socket", "requests", "urllib", "urllib3", "http", "httpx", "aiohttp", "ftplib",
    "smtplib", "telnetlib", "paramiko", "ctypes", "cffi", "pty", "webbrowser", "docker", "pexpect",
}
BLOCKED_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
BLOCKED_ATTRS = {
    ("os", "system"), ("os", "popen"), ("os", "execv"), ("os", "execve"), ("os", "execl"), ("os", "fork"),
    ("os", "spawnl"), ("os", "spawnv"), ("os", "kill"), ("os", "setuid"), ("os", "chmod"), ("os", "chown"),
}
NETWORK_DATA_FUNCS = {"fetch_openml", "fetch_20newsgroups", "fetch_california_housing", "fetch_covtype",
                      "fetch_lfw_people", "fetch_olivetti_faces", "fetch_kddcup99", "fetch_rcv1", "load_dataset"}
RESULT_MARKER = "SCIDISCOVERY_RESULT"


@dataclass
class SafetyReport:
    ok: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def message(self) -> str:
        return "; ".join(self.violations + self.warnings)


def check_code(code: str, require_result_marker: bool = True) -> SafetyReport:
    violations: list[str] = []
    warnings: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return SafetyReport(False, [f"SyntaxError: {e.msg} (line {e.lineno})"])

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in BLOCKED_MODULES:
                    violations.append(f"import of blocked module '{a.name}' (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in BLOCKED_MODULES:
                violations.append(f"import from blocked module '{node.module}' (line {node.lineno})")
            for a in node.names:
                if a.name in NETWORK_DATA_FUNCS:
                    violations.append(
                        f"'{a.name}' downloads data, but the sandbox has no network; use sklearn.datasets.load_* "
                        f"or synthetic data (line {node.lineno})")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in BLOCKED_CALLS:
                violations.append(f"call to blocked builtin '{f.id}()' (line {node.lineno})")
            if isinstance(f, ast.Attribute):
                if isinstance(f.value, ast.Name) and (f.value.id, f.attr) in BLOCKED_ATTRS:
                    violations.append(f"call to blocked function '{f.value.id}.{f.attr}()' (line {node.lineno})")
                if f.attr in NETWORK_DATA_FUNCS:
                    violations.append(
                        f"'{f.attr}' downloads data, but the sandbox has no network; use sklearn.datasets.load_* "
                        f"or synthetic data (line {node.lineno})")
        elif isinstance(node, ast.Attribute) and node.attr in {"__subclasses__", "__globals__", "__builtins__"}:
            violations.append(f"access to dunder attribute '{node.attr}' (line {node.lineno})")

    if require_result_marker and RESULT_MARKER not in code:
        violations.append(f"code never prints the required '{RESULT_MARKER}:' JSON line")
    if "random_state" not in code and "seed" not in code.lower():
        warnings.append("no random seed found; results may not be reproducible")
    return SafetyReport(ok=not violations, violations=violations, warnings=warnings)
