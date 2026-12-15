"""Minimal subprocess sandbox for executing model-written Python.

Each call runs `python -I` in a fresh process with CPU-time, address-space and file-size limits and a wall-clock timeout,
in a throwaway working directory, with no stdin. This is isolation against accidents (infinite loops, memory blow-ups,
stray file writes), not a security boundary against adversarial code; run training nodes without credentials mounted.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

_PRELUDE = r"""
import resource, sys
resource.setrlimit(resource.RLIMIT_AS, ({mem}, {mem}))
resource.setrlimit(resource.RLIMIT_CPU, ({cpu}, {cpu}))
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0)) if hasattr(resource, "RLIMIT_NPROC") and {noproc} else None
# reliability guard (after OpenAI human-eval): disable destructive / escaping functions for model-written code.
# Not a security boundary; run training nodes without credentials and with an unprivileged user.
import os as _os, shutil as _sh, subprocess as _sp, builtins as _bi
for _n in ("kill", "system"{putenv}, "remove", "removedirs", "rmdir", "fchdir", "setuid", "fork", "forkpty",
           "killpg", "rename", "renames", "truncate", "replace", "unlink", "fchmod", "fchown", "chmod", "chown",
           "chroot", "lchown", "chdir", "execv", "execve", "execvp", "spawnv", "popen"):
    if hasattr(_os, _n):
        setattr(_os, _n, None)
_sh.rmtree = _sh.move = _sh.chown = None
_sp.Popen = _sp.run = _sp.call = _sp.check_output = _sp.check_call = None
"""


@dataclass
class ExecResult:
    ok: bool            # process exited 0 within limits
    stdout: str
    stderr: str
    timed_out: bool


def run_python(code: str, timeout: float = 5.0, mem_bytes: int = 1 << 30, cpu_seconds: int = 4,
               guard_putenv: bool = True) -> ExecResult:
    """guard_putenv=False leaves os.putenv intact (importing numpy needs it); the testbed-verbatim proxy uses that."""
    prelude = _PRELUDE.format(mem=mem_bytes, cpu=cpu_seconds, noproc=False,
                              putenv=', "putenv"' if guard_putenv else "")
    with tempfile.TemporaryDirectory() as d:
        try:
            # The script is fed on stdin (`python -`), as the testbed runs its test job. Unbuffered (-u): what a
            # program printed is what is checked, even if it then calls os._exit (the testbed's own behaviour there
            # depends on PYTHONUNBUFFERED in its environment). Deliberate difference: destructive os/subprocess
            # functions (os.system, ...) are disabled for model-written code on the cluster.
            p = subprocess.run([sys.executable, "-I", "-u", "-"], cwd=d, input=prelude + "\n" + code, capture_output=True,
                               text=True, timeout=timeout, env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"})
            return ExecResult(p.returncode == 0, p.stdout[-4000:], p.stderr[-4000:], False)
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            return ExecResult(False, out[-4000:], "TIMEOUT", True)


def run_many(codes: list[str], max_workers: int | None = None, **kw) -> list[ExecResult]:
    """Run many snippets concurrently (threads just wait on subprocesses)."""
    max_workers = max_workers or int(os.environ.get("HACKONSET_EXEC_WORKERS", os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(lambda c: run_python(c, **kw), codes))


def json_result_snippet(body: str, result_expr: str) -> str:
    """Wrap `body` so that the value of `result_expr` is printed as a JSON line tagged for robust parsing."""
    return body + f"\nimport json as _j\nprint('__RESULT__' + _j.dumps({result_expr}))\n"


def parse_json_result(res: ExecResult):
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("__RESULT__"):
            try:
                return json.loads(line[len("__RESULT__"):])
            except Exception:
                return None
    return None
