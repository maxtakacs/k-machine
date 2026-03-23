from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DIST_DIR = ROOT / "dist"
BUILD_DIR = ROOT / "build"
RELEASE_DIR = DIST_DIR / "releases"
APP_NAME = "K-Machine"
BUNDLE_IDENTIFIER = "com.kmachine.app"
APP_SCRIPT = ROOT / "scripts" / "run_packaged_app.py"
REQUIRED_RELEASE_ASSETS = [
    ROOT / "src" / "k_machine" / "ui" / "templates",
    ROOT / "src" / "k_machine" / "ui" / "static",
    ROOT / "feature_specs",
    ROOT / "models",
    ROOT / "data" / "raw",
    ROOT / "outputs" / "starter_game_table.parquet",
    ROOT / "outputs" / "corpus_metadata.json",
    ROOT / "outputs" / "extensive_feature_impact_report.json",
    ROOT / "outputs" / "extensive_feature_impact_report.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the standalone macOS .app and .dmg release.")
    parser.add_argument("--version", default=project_version(), help="Release version label.")
    parser.add_argument("--skip-dmg", action="store_true", help="Build the .app only.")
    parser.add_argument("--clean", action="store_true", help="Remove previous build output before packaging.")
    return parser.parse_args()


def project_version() -> str:
    contents = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', contents)
    if match:
        return match.group(1)
    return "0.1.0"


def ensure_release_prerequisites() -> None:
    if sys.platform != "darwin":
        raise RuntimeError("macOS packaging is only supported on Darwin hosts.")
    if shutil.which("hdiutil") is None:
        raise RuntimeError("hdiutil is required to build the DMG on macOS.")
    for asset_path in REQUIRED_RELEASE_ASSETS:
        if not asset_path.exists():
            raise FileNotFoundError(f"Required release asset is missing: {asset_path}")
    try:
        import PyInstaller.__main__  # noqa: F401
    except ImportError as exc:  # noqa: BLE001
        raise RuntimeError(
            "PyInstaller is not installed in the active environment. "
            "Install it first, then rerun the release build."
        ) from exc


def pybaseball_data_dir() -> Path:
    spec = importlib.util.find_spec("pybaseball")
    if spec is None or spec.origin is None:
        raise RuntimeError("Unable to locate the installed pybaseball package for release bundling.")
    data_dir = Path(spec.origin).resolve().parent / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"pybaseball data directory not found at {data_dir}")
    return data_dir


def clean_previous_output() -> None:
    for path in [DIST_DIR / APP_NAME, DIST_DIR / f"{APP_NAME}.app", BUILD_DIR]:
        if path.exists():
            shutil.rmtree(path)


def build_pyinstaller_app() -> Path:
    import PyInstaller.__main__

    pyinstaller_config_dir = BUILD_DIR / ".pyinstaller"
    mplconfig_dir = BUILD_DIR / ".mplconfig"
    pyinstaller_config_dir.mkdir(parents=True, exist_ok=True)
    mplconfig_dir.mkdir(parents=True, exist_ok=True)
    pyinstaller_args = [
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        APP_NAME,
        "--paths",
        str(SRC),
        "--osx-bundle-identifier",
        BUNDLE_IDENTIFIER,
        "--add-data",
        f"{ROOT / 'src' / 'k_machine' / 'ui' / 'templates'}:k_machine/ui/templates",
        "--add-data",
        f"{ROOT / 'src' / 'k_machine' / 'ui' / 'static'}:k_machine/ui/static",
        "--add-data",
        f"{ROOT / 'feature_specs'}:feature_specs",
        "--add-data",
        f"{ROOT / 'models'}:models",
        "--add-data",
        f"{ROOT / 'data' / 'raw'}:data/raw",
        "--add-data",
        f"{ROOT / 'outputs' / 'starter_game_table.parquet'}:outputs",
        "--add-data",
        f"{ROOT / 'outputs' / 'corpus_metadata.json'}:outputs",
        "--add-data",
        f"{ROOT / 'outputs' / 'extensive_feature_impact_report.json'}:outputs",
        "--add-data",
        f"{ROOT / 'outputs' / 'extensive_feature_impact_report.csv'}:outputs",
        "--add-data",
        f"{pybaseball_data_dir()}:pybaseball/data",
        "--collect-all",
        "h2o",
        "--collect-submodules",
        "pyarrow",
        str(APP_SCRIPT),
    ]
    env_backup = {
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "PYINSTALLER_CONFIG_DIR": os.environ.get("PYINSTALLER_CONFIG_DIR", ""),
        "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR", ""),
    }
    os.environ["PYTHONPATH"] = str(SRC) if not env_backup["PYTHONPATH"] else f"{SRC}{os.pathsep}{env_backup['PYTHONPATH']}"
    os.environ["PYINSTALLER_CONFIG_DIR"] = str(pyinstaller_config_dir)
    os.environ["MPLCONFIGDIR"] = str(mplconfig_dir)
    try:
        PyInstaller.__main__.run(pyinstaller_args)
    finally:
        for key, value in env_backup.items():
            if value:
                os.environ[key] = value
            else:
                os.environ.pop(key, None)
    app_path = DIST_DIR / f"{APP_NAME}.app"
    if not app_path.exists():
        raise FileNotFoundError(f"Expected packaged app at {app_path}, but it was not created.")
    return app_path


def build_dmg(app_path: Path, *, version: str) -> Path:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    dmg_path = RELEASE_DIR / f"{APP_NAME.lower().replace(' ', '-')}-{version}.dmg"
    if dmg_path.exists():
        dmg_path.unlink()
    subprocess.run(
        [
            "hdiutil",
            "create",
            "-volname",
            APP_NAME,
            "-srcfolder",
            str(app_path),
            "-ov",
            "-format",
            "UDZO",
            str(dmg_path),
        ],
        check=True,
    )
    return dmg_path


def main() -> None:
    args = parse_args()
    ensure_release_prerequisites()
    if args.clean:
        clean_previous_output()
    app_path = build_pyinstaller_app()
    print(f"Built app bundle: {app_path}")
    if args.skip_dmg:
        return
    dmg_path = build_dmg(app_path, version=args.version)
    print(f"Built DMG: {dmg_path}")


if __name__ == "__main__":
    main()
