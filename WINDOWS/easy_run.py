"""Double-clickable source launcher with an isolated per-user environment."""

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "SharkmanV3"


def _environment_path() -> Path:
    # Reuse the original cache only if it belongs to the selected Python.
    legacy = DATA_DIR / "venv-windows"
    try:
        lines = (legacy / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        lines = []
    config = dict(line.split(" = ", 1) for line in lines if " = " in line)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if (config.get("version", "").startswith(version + ".")
            and Path(config.get("home", "")) == Path(sys.base_prefix)
            and not sysconfig.get_config_var("Py_GIL_DISABLED")
            and Path(config.get("executable", "")).name.lower() in {"python.exe", "pythonw.exe"}):
        return legacy
    abi = sysconfig.get_config_var("SOABI") or f"py{version}-{sysconfig.get_platform()}"
    return DATA_DIR / f"venv-windows-{abi}"


VENV = _environment_path()


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def _bootstrap() -> Path:
    python = _venv_python()
    stamp = VENV / ".sharkman-requirements-v2"
    creating = not python.exists()
    if creating:
        print("Creating SharkmanV3's local Python environment ...")
        venv.EnvBuilder(with_pip=True, clear=False).create(VENV)
    requirements = ROOT / "requirements.txt"
    fingerprint = str(requirements.stat().st_mtime_ns)
    if creating or not stamp.exists() or stamp.read_text(encoding="utf-8").strip() != fingerprint:
        print("Installing SharkmanV3 dependencies ...")
        subprocess.check_call([
            str(python), "-I", "-m", "pip", "install", "--disable-pip-version-check",
            "--only-binary=numpy,opencv-python,pillow", "-r", str(requirements),
        ])
        stamp.write_text(fingerprint, encoding="utf-8")
    return python


def _setup_error(message: str) -> int:
    print(message)
    print("Use standard 64-bit CPython 3.12 with Tk. From the extracted project folder run:")
    print(r'py -3.12 ".\WINDOWS\easy_run.py"')
    if sys.stdin and sys.stdin.isatty():
        try:
            input("Press Enter to close ...")
        except EOFError:
            pass
    return 2


def main() -> int:
    if sys.platform != "win32":
        print("Use LINUX/easy_run_linux.py on Linux/Sober.")
        return 1
    if sys.version_info < (3, 11):
        return _setup_error("SharkmanV3 needs Python 3.11 or newer.")
    try:
        python = _bootstrap()
    except subprocess.CalledProcessError:
        return _setup_error(
            f"Package installation failed on Python {sys.version.split()[0]} ({sysconfig.get_platform()}). "
            "Check the pip error above. If no matching distribution was found, "
            "a prebuilt package may be unavailable for this Python."
        )
    except OSError as exc:
        return _setup_error(f"Could not prepare the Python environment: {exc}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.call([str(python), "-m", "sharkman", *sys.argv[1:]], cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
