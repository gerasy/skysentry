"""Shared process/port helpers for the capture and demo orchestrators."""

from __future__ import annotations

import socket
import subprocess
import sys
import sysconfig
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CORE_BIN = REPO / "core" / "target" / "release" / "skysentry-core"
REPLAY = REPO / "tools" / "replay.py"


def core_binary() -> Path:
    if not CORE_BIN.exists():
        raise SystemExit(f"{CORE_BIN} not found - run `make build` first")
    return CORE_BIN


def python_paths() -> list[str]:
    """sys.path entries the embedded interpreter needs: the ml package and
    this venv's site-packages (embedded CPython knows nothing about venvs)."""
    return [str(REPO / "ml" / "src"), sysconfig.get_paths()["purelib"]]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_healthy(http: str, timeout_s: float) -> None:
    """Poll /healthz until 200 (scorer loaded + warmed up) or die trying."""
    deadline = time.monotonic() + timeout_s
    url = f"http://{http}/healthz"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError):
            pass
        time.sleep(0.2)
    raise SystemExit(f"service on {http} not healthy after {timeout_s:.0f}s")


def fetch(http: str, path: str) -> bytes:
    with urllib.request.urlopen(f"http://{http}{path}", timeout=5.0) as resp:
        return bytes(resp.read())


def terminate(proc: subprocess.Popen[bytes], grace_s: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        print("process ignored SIGTERM, killing", file=sys.stderr)
        proc.kill()
        proc.wait()
