from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser

from k_machine.app_paths import ensure_app_storage_ready
from k_machine.automation.line_pull import run_daily_line_pull
from k_machine.ui.app import create_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="K-Machine packaged app entry point.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--automation-run-lines", action="store_true")
    return parser.parse_args()


def _open_browser_later(url: str) -> None:
    time.sleep(1.2)
    webbrowser.open(url)


def main() -> None:
    args = parse_args()
    ensure_app_storage_ready()
    if args.automation_run_lines:
        result = run_daily_line_pull()
        print(json.dumps(result.__dict__, indent=2))
        return

    app = create_app()
    if not args.no_browser:
        threading.Thread(
            target=_open_browser_later,
            args=(f"http://{args.host}:{args.port}",),
            daemon=True,
        ).start()
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
