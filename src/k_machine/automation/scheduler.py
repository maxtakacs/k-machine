from __future__ import annotations

import plistlib
import subprocess
import sys
from pathlib import Path

from k_machine.app_paths import is_packaged_runtime, repo_root
from k_machine.settings import load_line_pull_automation_settings, save_line_pull_automation_settings


LAUNCH_AGENT_LABEL = "com.kmachine.daily-line-pull"
LAUNCH_AGENT_DIR = Path.home() / "Library" / "LaunchAgents"
LAUNCH_AGENT_PATH = LAUNCH_AGENT_DIR / f"{LAUNCH_AGENT_LABEL}.plist"


def _program_arguments() -> list[str]:
    if is_packaged_runtime():
        return [str(Path(sys.executable).resolve()), "--automation-run-lines"]
    return [
        str(Path(sys.executable).resolve()),
        str(repo_root() / "scripts" / "run_packaged_task.py"),
        "--automation-run-lines",
    ]


def _launch_agent_payload(*, hour: int, minute: int) -> dict:
    return {
        "Label": LAUNCH_AGENT_LABEL,
        "ProgramArguments": _program_arguments(),
        "StartCalendarInterval": {
            "Hour": int(hour),
            "Minute": int(minute),
        },
        "RunAtLoad": False,
        "StandardOutPath": str((Path.home() / "Library" / "Logs" / "k-machine-daily-lines.log").resolve()),
        "StandardErrorPath": str((Path.home() / "Library" / "Logs" / "k-machine-daily-lines.err.log").resolve()),
    }


def install_launch_agent(*, hour: int, minute: int) -> Path:
    LAUNCH_AGENT_DIR.mkdir(parents=True, exist_ok=True)
    payload = _launch_agent_payload(hour=hour, minute=minute)
    LAUNCH_AGENT_PATH.write_bytes(plistlib.dumps(payload))
    _run_launchctl("bootout", ignore_failure=True)
    _run_launchctl("bootstrap")
    automation_settings = load_line_pull_automation_settings()
    automation_settings["enabled"] = True
    automation_settings["hour"] = int(hour)
    automation_settings["minute"] = int(minute)
    save_line_pull_automation_settings(automation_settings)
    return LAUNCH_AGENT_PATH


def remove_launch_agent() -> None:
    _run_launchctl("bootout", ignore_failure=True)
    if LAUNCH_AGENT_PATH.exists():
        LAUNCH_AGENT_PATH.unlink()
    automation_settings = load_line_pull_automation_settings()
    automation_settings["enabled"] = False
    save_line_pull_automation_settings(automation_settings)


def launch_agent_installed() -> bool:
    return LAUNCH_AGENT_PATH.exists()


def _run_launchctl(command: str, *, ignore_failure: bool = False) -> None:
    cmd = [
        "launchctl",
        command,
        f"gui/{_user_uid()}",
        str(LAUNCH_AGENT_PATH),
    ]
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 and not ignore_failure:
        stderr = completed.stderr.strip()
        stdout = completed.stdout.strip()
        detail = stderr or stdout or "Unknown launchctl error."
        raise RuntimeError(f"launchctl {command} failed: {detail}")


def _user_uid() -> int:
    return int(subprocess.check_output(["id", "-u"], text=True).strip())
