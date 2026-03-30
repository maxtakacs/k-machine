from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

from k_machine.config import ODDS_SAVED_CONSENSUS_GROUPS_PATH


def _read_groups(path=ODDS_SAVED_CONSENSUS_GROUPS_PATH) -> list[dict]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="ascii"))
    groups = payload.get("groups", [])
    return [group for group in groups if isinstance(group, dict)]


def _write_groups(groups: list[dict], path=ODDS_SAVED_CONSENSUS_GROUPS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"groups": groups}, indent=2, sort_keys=True), encoding="ascii")


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_spec_names(spec_names: list[str]) -> list[str]:
    ordered: list[str] = []
    for spec_name in spec_names:
        normalized = str(spec_name).strip()
        if normalized and normalized not in ordered:
            ordered.append(normalized)
    return ordered


def load_saved_consensus_groups(path=ODDS_SAVED_CONSENSUS_GROUPS_PATH) -> list[dict]:
    groups = _read_groups(path)
    return sorted(
        [
            {
                "id": str(group.get("id", "")),
                "name": str(group.get("name", "")).strip(),
                "spec_names": _normalize_spec_names(group.get("spec_names", [])),
                "created_at": str(group.get("created_at", "")),
            }
            for group in groups
            if str(group.get("id", "")).strip() and str(group.get("name", "")).strip()
        ],
        key=lambda group: (str(group.get("name", "")).casefold(), str(group.get("created_at", ""))),
    )


def save_consensus_group(name: str, spec_names: list[str], path=ODDS_SAVED_CONSENSUS_GROUPS_PATH) -> dict:
    normalized_name = str(name).strip()
    normalized_specs = _normalize_spec_names(spec_names)
    if not normalized_name:
        raise ValueError("Consensus name is required.")
    if len(normalized_specs) < 2:
        raise ValueError("Select at least two specs before saving a consensus.")

    groups = load_saved_consensus_groups(path)
    if any(group["name"].casefold() == normalized_name.casefold() for group in groups):
        raise ValueError(f'A saved consensus named "{normalized_name}" already exists.')

    group = {
        "id": uuid4().hex,
        "name": normalized_name,
        "spec_names": normalized_specs,
        "created_at": _timestamp(),
    }
    groups.append(group)
    _write_groups(groups, path)
    return group


def delete_consensus_group(group_id: str, path=ODDS_SAVED_CONSENSUS_GROUPS_PATH) -> bool:
    normalized_group_id = str(group_id).strip()
    if not normalized_group_id:
        return False
    groups = load_saved_consensus_groups(path)
    filtered = [group for group in groups if group["id"] != normalized_group_id]
    if len(filtered) == len(groups):
        return False
    _write_groups(filtered, path)
    return True
