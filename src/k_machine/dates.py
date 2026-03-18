from __future__ import annotations

import pandas as pd


def ordinal_suffix(day: int) -> str:
    if 11 <= day % 100 <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


def human_date(value: object) -> str:
    if value is None or value == "":
        return ""
    timestamp = pd.to_datetime(value)
    return (
        f"{timestamp.strftime('%B')} "
        f"{timestamp.day}{ordinal_suffix(timestamp.day)}, "
        f"{timestamp.year}"
    )
