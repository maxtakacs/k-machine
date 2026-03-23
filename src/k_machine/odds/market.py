from __future__ import annotations

import math
import statistics

import pandas as pd


COMMON_STRIKEOUT_LINES = [4.5, 5.5, 6.5, 7.5, 8.5, 9.5]
PROBABILITY_BUCKET_STEP = 0.1
LOG_LOSS_EPSILON = 1e-6


def implied_probability_from_american(price: float | int | None) -> float | None:
    if price is None or pd.isna(price):
        return None
    numeric_price = float(price)
    if numeric_price == 0.0:
        return None
    if numeric_price > 0.0:
        return float(100.0 / (numeric_price + 100.0))
    absolute_price = abs(numeric_price)
    return float(absolute_price / (absolute_price + 100.0))


def profit_multiple_from_american(price: float | int | None) -> float | None:
    if price is None or pd.isna(price):
        return None
    numeric_price = float(price)
    if numeric_price == 0.0:
        return None
    if numeric_price > 0.0:
        return float(numeric_price / 100.0)
    return float(100.0 / abs(numeric_price))


def fair_american_from_probabilities(
    *,
    win_probability: float | None,
    push_probability: float = 0.0,
) -> int | None:
    if win_probability is None or pd.isna(win_probability):
        return None
    normalized_win = min(max(float(win_probability), LOG_LOSS_EPSILON), 1.0 - LOG_LOSS_EPSILON)
    normalized_push = min(max(float(push_probability), 0.0), 1.0 - normalized_win)
    loss_probability = max(0.0, 1.0 - normalized_win - normalized_push)
    profit_multiple = loss_probability / normalized_win
    if profit_multiple >= 1.0:
        return int(round(profit_multiple * 100.0))
    return int(round(-100.0 / max(profit_multiple, LOG_LOSS_EPSILON)))


def expected_value_per_unit(
    *,
    win_probability: float | None,
    loss_probability: float | None,
    price: float | int | None,
) -> float | None:
    profit_multiple = profit_multiple_from_american(price)
    if profit_multiple is None or win_probability is None or loss_probability is None:
        return None
    return float(float(win_probability) * profit_multiple - float(loss_probability))


def actual_over_hit(actual_strikeouts: float | int | None, line: float | int | None) -> bool | None:
    if actual_strikeouts is None or line is None or pd.isna(actual_strikeouts) or pd.isna(line):
        return None
    numeric_actual = float(actual_strikeouts)
    numeric_line = float(line)
    if abs(numeric_line - round(numeric_line)) < 1e-9 and abs(numeric_actual - numeric_line) < 1e-9:
        return None
    return bool(numeric_actual > numeric_line)


def _poisson_support_limit(mean_value: float, line_value: float) -> int:
    return max(
        25,
        int(math.ceil(mean_value + 12.0 * math.sqrt(mean_value + 1.0))),
        int(math.floor(line_value)) + 25,
    )


def poisson_line_probabilities(predicted_strikeouts: float, line: float | int) -> dict[str, float]:
    mean_value = max(float(predicted_strikeouts), LOG_LOSS_EPSILON)
    line_value = float(line)
    support_limit = _poisson_support_limit(mean_value, line_value)

    probabilities: list[float] = [math.exp(-mean_value)]
    for count in range(1, support_limit + 1):
        probabilities.append(probabilities[-1] * mean_value / float(count))

    cumulative_probability = float(sum(probabilities))
    tail_probability = max(0.0, 1.0 - cumulative_probability)

    if abs(line_value - round(line_value)) < 1e-9:
        push_count = int(round(line_value))
        push_probability = probabilities[push_count] if push_count <= support_limit else 0.0
        under_probability = float(sum(probabilities[:push_count]))
        over_probability = max(0.0, 1.0 - under_probability - push_probability)
    else:
        push_probability = 0.0
        under_probability = float(sum(probabilities[: int(math.floor(line_value)) + 1]))
        over_probability = max(0.0, tail_probability + float(sum(probabilities[int(math.floor(line_value)) + 1 :])))

    over_probability = min(max(over_probability, 0.0), 1.0)
    under_probability = min(max(under_probability, 0.0), 1.0)
    push_probability = min(max(push_probability, 0.0), 1.0)
    return {
        "over_probability": over_probability,
        "under_probability": under_probability,
        "push_probability": push_probability,
        "clear_line_probability": over_probability,
        "under_loss_probability": over_probability,
        "over_loss_probability": under_probability,
    }


def build_common_line_probabilities(
    predicted_strikeouts: float,
    *,
    lines: list[float] | None = None,
) -> list[dict[str, float | int | None]]:
    selected_lines = lines or COMMON_STRIKEOUT_LINES
    rows: list[dict[str, float | int | None]] = []
    for line in selected_lines:
        line_value = float(line)
        probabilities = poisson_line_probabilities(predicted_strikeouts, line_value)
        rows.append(
            {
                "line": line_value,
                **probabilities,
                "fair_over_price": fair_american_from_probabilities(
                    win_probability=probabilities["over_probability"],
                    push_probability=probabilities["push_probability"],
                ),
                "fair_under_price": fair_american_from_probabilities(
                    win_probability=probabilities["under_probability"],
                    push_probability=probabilities["push_probability"],
                ),
            }
        )
    return rows


def _median_price(prices: list[float]) -> float | None:
    if not prices:
        return None
    return float(statistics.median(prices))


def extract_market_prices(line_summary: dict | None) -> dict[str, float | None]:
    if not line_summary:
        return {
            "best_over_price": None,
            "best_under_price": None,
            "consensus_over_price": None,
            "consensus_under_price": None,
        }

    line_value = float(line_summary["line"])
    bookmaker_rows = list(line_summary.get("bookmakers", []))
    matching_line_rows = [
        bookmaker
        for bookmaker in bookmaker_rows
        if bookmaker.get("line") is not None and abs(float(bookmaker["line"]) - line_value) < 1e-9
    ]
    relevant_rows = matching_line_rows or bookmaker_rows
    over_prices = [float(bookmaker["over_price"]) for bookmaker in relevant_rows if bookmaker.get("over_price") is not None]
    under_prices = [float(bookmaker["under_price"]) for bookmaker in relevant_rows if bookmaker.get("under_price") is not None]
    return {
        "best_over_price": (max(over_prices) if over_prices else None),
        "best_under_price": (max(under_prices) if under_prices else None),
        "consensus_over_price": _median_price(over_prices),
        "consensus_under_price": _median_price(under_prices),
    }


def build_market_probability_summary(
    *,
    predicted_strikeouts: float,
    line_summary: dict | None,
    actual_strikeouts: float | int | None = None,
) -> dict[str, float | int | str | bool | None]:
    if not line_summary:
        return {}

    line_value = float(line_summary["line"])
    probabilities = poisson_line_probabilities(predicted_strikeouts, line_value)
    prices = extract_market_prices(line_summary)
    fair_over_price = fair_american_from_probabilities(
        win_probability=probabilities["over_probability"],
        push_probability=probabilities["push_probability"],
    )
    fair_under_price = fair_american_from_probabilities(
        win_probability=probabilities["under_probability"],
        push_probability=probabilities["push_probability"],
    )
    over_ev = expected_value_per_unit(
        win_probability=probabilities["over_probability"],
        loss_probability=probabilities["over_loss_probability"],
        price=prices["best_over_price"],
    )
    under_ev = expected_value_per_unit(
        win_probability=probabilities["under_probability"],
        loss_probability=probabilities["under_loss_probability"],
        price=prices["best_under_price"],
    )

    recommended_side = None
    recommended_price = None
    recommended_ev = None
    if over_ev is not None and (under_ev is None or over_ev >= under_ev) and over_ev > 0.0:
        recommended_side = "over"
        recommended_price = prices["best_over_price"]
        recommended_ev = over_ev
    elif under_ev is not None and under_ev > 0.0:
        recommended_side = "under"
        recommended_price = prices["best_under_price"]
        recommended_ev = under_ev

    actual_over = actual_over_hit(actual_strikeouts, line_value)
    recommended_outcome = None
    recommended_roi = None
    if recommended_side is not None and recommended_price is not None and actual_strikeouts is not None:
        if actual_over is None:
            recommended_outcome = "push"
            recommended_roi = 0.0
        elif (recommended_side == "over" and actual_over) or (recommended_side == "under" and not actual_over):
            recommended_outcome = "win"
            recommended_roi = profit_multiple_from_american(recommended_price)
        else:
            recommended_outcome = "loss"
            recommended_roi = -1.0

    return {
        "distribution": "poisson",
        "clear_line_probability": probabilities["clear_line_probability"],
        "over_probability": probabilities["over_probability"],
        "under_probability": probabilities["under_probability"],
        "push_probability": probabilities["push_probability"],
        "actual_over_hit": actual_over,
        "fair_over_price": fair_over_price,
        "fair_under_price": fair_under_price,
        "best_over_price": prices["best_over_price"],
        "best_under_price": prices["best_under_price"],
        "consensus_over_price": prices["consensus_over_price"],
        "consensus_under_price": prices["consensus_under_price"],
        "market_over_probability": implied_probability_from_american(prices["best_over_price"]),
        "market_under_probability": implied_probability_from_american(prices["best_under_price"]),
        "over_expected_value": over_ev,
        "under_expected_value": under_ev,
        "recommended_bet_side": recommended_side,
        "recommended_bet_price": recommended_price,
        "recommended_bet_ev": recommended_ev,
        "recommended_bet_outcome": recommended_outcome,
        "recommended_bet_roi": recommended_roi,
    }


def _probability_bucket_label(probability: float) -> str:
    bounded_probability = min(max(float(probability), 0.0), 1.0)
    lower = min(int(bounded_probability / PROBABILITY_BUCKET_STEP) * PROBABILITY_BUCKET_STEP, 0.9)
    upper = min(lower + PROBABILITY_BUCKET_STEP, 1.0)
    return f"{int(round(lower * 100)):02d}-{int(round(upper * 100)):02d}%"


def summarize_market_frame(frame: pd.DataFrame) -> dict[str, object]:
    summary: dict[str, object] = {
        "market_rows": int(len(frame)),
        "calibration_rows": 0,
        "brier_score": None,
        "log_loss": None,
        "avg_over_probability": None,
        "actual_over_rate": None,
        "positive_ev_rows": 0,
        "avg_over_ev": None,
        "avg_under_ev": None,
        "recommended_bets": 0,
        "recommended_pending": 0,
        "recommended_wins": 0,
        "recommended_losses": 0,
        "recommended_pushes": 0,
        "recommended_win_rate": None,
        "recommended_roi": None,
        "avg_recommended_ev": None,
        "avg_realized_edge": None,
        "calibration_buckets": [],
    }
    if frame.empty:
        return summary

    working = frame.copy()
    working["over_probability"] = pd.to_numeric(working.get("over_probability"), errors="coerce")
    working["under_probability"] = pd.to_numeric(working.get("under_probability"), errors="coerce")
    working["over_expected_value"] = pd.to_numeric(working.get("over_expected_value"), errors="coerce")
    working["under_expected_value"] = pd.to_numeric(working.get("under_expected_value"), errors="coerce")
    working["recommended_bet_ev"] = pd.to_numeric(working.get("recommended_bet_ev"), errors="coerce")
    working["recommended_bet_roi"] = pd.to_numeric(working.get("recommended_bet_roi"), errors="coerce")
    working["realized_edge"] = pd.to_numeric(working.get("realized_edge"), errors="coerce")

    if "actual_over_hit" in working.columns:
        working["actual_over_hit"] = working["actual_over_hit"].map(
            lambda value: None if pd.isna(value) else bool(value)
        )
    else:
        working["actual_over_hit"] = None

    summary["positive_ev_rows"] = int(
        ((working["over_expected_value"] > 0.0) | (working["under_expected_value"] > 0.0)).fillna(False).sum()
    )
    summary["avg_over_ev"] = (
        float(working["over_expected_value"].dropna().mean()) if working["over_expected_value"].notna().any() else None
    )
    summary["avg_under_ev"] = (
        float(working["under_expected_value"].dropna().mean()) if working["under_expected_value"].notna().any() else None
    )
    summary["avg_realized_edge"] = (
        float(working["realized_edge"].dropna().mean()) if working["realized_edge"].notna().any() else None
    )

    calibration_rows = working[working["over_probability"].notna() & working["actual_over_hit"].notna()].copy()
    summary["calibration_rows"] = int(len(calibration_rows))
    if not calibration_rows.empty:
        probabilities = calibration_rows["over_probability"].astype(float).clip(LOG_LOSS_EPSILON, 1.0 - LOG_LOSS_EPSILON)
        actuals = calibration_rows["actual_over_hit"].astype(float)
        summary["brier_score"] = float(((probabilities - actuals) ** 2).mean())
        summary["log_loss"] = float(
            -(
                actuals * probabilities.map(math.log)
                + (1.0 - actuals) * (1.0 - probabilities).map(math.log)
            ).mean()
        )
        summary["avg_over_probability"] = float(probabilities.mean())
        summary["actual_over_rate"] = float(actuals.mean())

        calibration_rows["probability_bucket"] = calibration_rows["over_probability"].map(_probability_bucket_label)
        bucket_rows: list[dict[str, object]] = []
        for bucket_label, bucket_frame in calibration_rows.groupby("probability_bucket", sort=True):
            bucket_probabilities = bucket_frame["over_probability"].astype(float)
            bucket_actuals = bucket_frame["actual_over_hit"].astype(float)
            bucket_rows.append(
                {
                    "bucket": str(bucket_label),
                    "count": int(len(bucket_frame)),
                    "mean_probability": float(bucket_probabilities.mean()),
                    "actual_rate": float(bucket_actuals.mean()),
                }
            )
        summary["calibration_buckets"] = bucket_rows

    if "recommended_bet_side" not in working.columns:
        return summary

    recommended_rows = working[working["recommended_bet_side"].notna()].copy()
    if "recommended_bet_outcome" not in recommended_rows.columns:
        summary["avg_recommended_ev"] = (
            float(recommended_rows["recommended_bet_ev"].dropna().mean())
            if "recommended_bet_ev" in recommended_rows.columns and recommended_rows["recommended_bet_ev"].notna().any()
            else None
        )
        return summary

    summary["recommended_pending"] = int(recommended_rows["recommended_bet_outcome"].isna().sum())
    settled_recommended_rows = recommended_rows[recommended_rows["recommended_bet_outcome"].notna()].copy()
    summary["recommended_bets"] = int(len(settled_recommended_rows))
    summary["avg_recommended_ev"] = (
        float(recommended_rows["recommended_bet_ev"].dropna().mean()) if recommended_rows["recommended_bet_ev"].notna().any() else None
    )
    if settled_recommended_rows.empty:
        return summary

    wins = int((settled_recommended_rows["recommended_bet_outcome"] == "win").sum())
    losses = int((settled_recommended_rows["recommended_bet_outcome"] == "loss").sum())
    pushes = int((settled_recommended_rows["recommended_bet_outcome"] == "push").sum())
    graded = wins + losses
    summary["recommended_wins"] = wins
    summary["recommended_losses"] = losses
    summary["recommended_pushes"] = pushes
    summary["recommended_win_rate"] = float(wins / graded) if graded else None
    summary["recommended_roi"] = (
        float(settled_recommended_rows["recommended_bet_roi"].dropna().mean())
        if settled_recommended_rows["recommended_bet_roi"].notna().any()
        else None
    )
    return summary
