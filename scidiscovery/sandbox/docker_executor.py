"""Run generated experiment code inside an isolated Docker container.

Isolation controls applied to every run:
  * --network none                 no network access
  * --read-only + tmpfs /tmp       immutable root filesystem
  * code mounted read-only         only /workspace/output is writable
  * --memory/--memory-swap/--cpus/--pids-limit  resource limits
  * --cap-drop ALL, no-new-privileges, non-root user (65534:65534 "nobody")
  * wall-clock timeout, then `docker kill`

If Docker is not available the executor refuses to run (status
"sandbox_unavailable"). Generated code is never executed on the host.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .code_safety import RESULT_MARKER, check_code

log = logging.getLogger(__name__)

SANDBOX_DIR = Path(__file__).resolve().parent.parent.parent / "sandbox"
MAX_LOG_CHARS = 20000


@dataclass
class ExecutionResult:
    status: str  # success | error | timeout | rejected | sandbox_unavailable
    exit_code: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    result: Optional[dict] = None
    artifacts: list[str] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def parse_result(stdout: str, output_dir: Path | None = None) -> Optional[dict]:
    """Find the experiment's result JSON (last marker line wins, result.json as fallback)."""
    found = None
    for line in stdout.splitlines():
        if line.startswith(RESULT_MARKER + ":"):
            try:
                found = json.loads(line.split(":", 1)[1].strip())
            except json.JSONDecodeError:
                continue
    if found is None and output_dir and (output_dir / "result.json").exists():
        try:
            found = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return found if isinstance(found, dict) else None


def _truncate(s: str) -> str:
    if len(s) <= MAX_LOG_CHARS:
        return s
    half = MAX_LOG_CHARS // 2
    return s[:half] + f"\n...[truncated {len(s) - MAX_LOG_CHARS} chars]...\n" + s[-half:]


class DockerSandbox:
    def __init__(
        self,
        image: str = "scidiscovery-sandbox:latest",
        timeout_s: int = 300,
        memory: str = "2g",
        cpus: float = 2.0,
        pids_limit: int = 256,
        docker_bin: str | None = None,
    ) -> None:
        self.image = image
        self.timeout_s = timeout_s
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.docker_bin = docker_bin or shutil.which("docker") or "docker"

    @classmethod
    def from_settings(cls, s) -> "DockerSandbox":
        return cls(s.sandbox_image, s.sandbox_timeout_s, s.sandbox_memory, s.sandbox_cpus, s.sandbox_pids_limit)

    # ----------------------------------------------------------- availability
    def status(self) -> dict:
        """Return {'docker': bool, 'image': bool, 'detail': str}."""
        if not shutil.which(self.docker_bin) and not Path(self.docker_bin).exists():
            return {"docker": False, "image": False, "detail": "docker CLI not found on PATH"}
        try:
            r = subprocess.run([self.docker_bin, "info", "--format", "{{.ServerVersion}}"],
                               capture_output=True, text=True, timeout=15)
            if r.returncode != 0:
                return {"docker": False, "image": False, "detail": (r.stderr or "docker daemon not reachable").strip()[:300]}
            img = subprocess.run([self.docker_bin, "image", "inspect", self.image], capture_output=True, timeout=15)
            return {"docker": True, "image": img.returncode == 0,
                    "detail": f"Docker {r.stdout.strip()}" + ("" if img.returncode == 0 else f"; image {self.image} not built")}
        except (OSError, subprocess.TimeoutExpired) as e:
            return {"docker": False, "image": False, "detail": str(e)[:300]}

    def available(self) -> bool:
        s = self.status()
        return s["docker"] and s["image"]

    def build_image(self) -> tuple[bool, str]:
        r = subprocess.run([self.docker_bin, "build", "-t", self.image, str(SANDBOX_DIR)],
                           capture_output=True, text=True, timeout=1800)
        return r.returncode == 0, (r.stdout + r.stderr)[-4000:]

    # -------------------------------------------------------------- execution
    def build_command(self, name: str, code_dir: Path, out_dir: Path) -> list[str]:
        return [
            self.docker_bin, "run", "--rm", "--name", name,
            "--network", "none",
            "--read-only",
            "--tmpfs", "/tmp:rw,size=512m",
            "--memory", self.memory, "--memory-swap", self.memory,
            "--cpus", str(self.cpus),
            "--pids-limit", str(self.pids_limit),
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "-e", "MPLCONFIGDIR=/tmp", "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "PYTHONUNBUFFERED=1", "-e", "OUTPUT_DIR=/workspace/output",
            "-v", f"{code_dir.resolve()}:/workspace/code:ro",
            "-v", f"{out_dir.resolve()}:/workspace/output:rw",
            "-w", "/workspace/output",
            self.image, "python", "/workspace/code/experiment.py",
        ]

    def run(self, code: str, workdir: Path) -> ExecutionResult:
        safety = check_code(code)
        if not safety.ok:
            return ExecutionResult(status="rejected", stderr="Static safety check failed: " + safety.message(),
                                   message=safety.message())
        st = self.status()
        if not (st["docker"] and st["image"]):
            return ExecutionResult(
                status="sandbox_unavailable",
                message=f"Docker sandbox unavailable ({st['detail']}). Generated code was NOT executed. "
                        "Install Docker and run `python -m scidiscovery.cli build-sandbox`.",
            )

        code_dir, out_dir = workdir / "code", workdir / "output"
        for d in (code_dir, out_dir):
            d.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(out_dir, 0o777)  # container runs as nobody
        except OSError:
            pass
        (code_dir / "experiment.py").write_text(code, encoding="utf-8")

        name = f"scidisc-{uuid.uuid4().hex[:10]}"
        cmd = self.build_command(name, code_dir, out_dir)
        log.info("Sandbox run %s (timeout %ss)", name, self.timeout_s)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s,
                               encoding="utf-8", errors="replace")
            dur = time.time() - t0
            status = "success" if p.returncode == 0 else "error"
            stdout, stderr, code_ = p.stdout, p.stderr, p.returncode
            if p.returncode == 137:
                stderr += "\n[sandbox] process killed (likely out of memory limit %s)" % self.memory
        except subprocess.TimeoutExpired as e:
            subprocess.run([self.docker_bin, "kill", name], capture_output=True, timeout=30)
            dur = time.time() - t0
            status, code_ = "timeout", None
            stdout = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr = f"[sandbox] timed out after {self.timeout_s}s and was killed"

        result = parse_result(stdout, out_dir)
        if status == "success" and result is None:
            status = "error"
            stderr += f"\n[sandbox] script finished but did not print a '{RESULT_MARKER}:' JSON line"
        artifacts = sorted(str(p) for p in out_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".svg", ".csv", ".json"})
        return ExecutionResult(status=status, exit_code=code_, stdout=_truncate(stdout), stderr=_truncate(stderr),
                               duration_s=round(dur, 2), result=result, artifacts=artifacts,
                               message="; ".join(safety.warnings))
