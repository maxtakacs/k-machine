from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from k_machine.config import DEFAULT_MODEL_TYPE, MODEL_CATALOG
from k_machine.features.baseline import resolve_pitcher_name
from k_machine.odds.market import summarize_market_frame
from k_machine.odds.service import build_matchup_line_context, line_context_to_comparison, normalize_team_code
from k_machine.predict.service import predict_matchup


STRIKEOUT_BUCKETS = [
    {"label": "0-2", "min": 0.0, "max": 2.0},
    {"label": "3-4", "min": 3.0, "max": 4.0},
    {"label": "5-6", "min": 5.0, "max": 6.0},
    {"label": "7-8", "min": 7.0, "max": 8.0},
    {"label": "9+", "min": 9.0, "max": None},
]


def strikeout_bucket(value: float | int | None) -> str | None:
    if value is None or pd.isna(value):
        return None
    numeric_value = float(value)
    for bucket in STRIKEOUT_BUCKETS:
        minimum = float(bucket["min"])
        maximum = bucket["max"]
        if numeric_value < minimum:
            continue
        if maximum is None or numeric_value <= float(maximum):
            return str(bucket["label"])
    return None


def _stable_matchup_id(game_date: pd.Timestamp, pitcher: str, opponent_team: str, home_start: bool) -> str:
    return "|".join(
        [
            pd.to_datetime(game_date).strftime("%Y-%m-%d"),
            pitcher.casefold(),
            normalize_team_code(opponent_team),
            str(int(bool(home_start))),
        ]
    )


def _backtest_candidates(
    *,
    starts: pd.DataFrame,
    date_from: pd.Timestamp,
    date_to: pd.Timestamp,
    pitcher: str | None = None,
    opponent_team: str | None = None,
) -> pd.DataFrame:
    normalized_from = pd.to_datetime(date_from).normalize()
    normalized_to = pd.to_datetime(date_to).normalize()
    if normalized_to < normalized_from:
        raise ValueError("Backtest end date must be on or after the start date.")

    frame = starts.copy()
    frame["game_date"] = pd.to_datetime(frame["game_date"]).dt.normalize()
    mask = (frame["game_date"] >= normalized_from) & (frame["game_date"] <= normalized_to)

    resolved_pitcher: str | None = None
    if pitcher:
        resolved_pitcher = resolve_pitcher_name(frame, pitcher)
        mask &= frame["player_name"] == resolved_pitcher
    if opponent_team:
        mask &= frame["batting_team"].astype(str).str.upper() == normalize_team_code(opponent_team)

    filtered = frame.loc[mask].sort_values(["game_date", "game_pk", "home_start", "player_name"]).reset_index(drop=True)
    if filtered.empty:
        date_label = (
            normalized_from.strftime("%Y-%m-%d")
            if normalized_from == normalized_to
            else f"{normalized_from.strftime('%Y-%m-%d')} through {normalized_to.strftime('%Y-%m-%d')}"
        )
        filters = []
        if resolved_pitcher:
            filters.append(f"pitcher '{resolved_pitcher}'")
        if opponent_team:
            filters.append(f"opponent '{normalize_team_code(opponent_team)}'")
        suffix = f" for {' and '.join(filters)}" if filters else ""
        raise ValueError(f"No historical starts were found for {date_label}{suffix}.")
    return filtered


def _feature_snapshot_meta(feature_row: dict) -> dict[str, object]:
    total_features = len(feature_row)
    missing_feature_count = sum(1 for value in feature_row.values() if pd.isna(value))
    return {
        "feature_count": total_features,
        "missing_feature_count": missing_feature_count,
        "present_feature_count": total_features - missing_feature_count,
    }


def _prediction_record(
    *,
    start_row: pd.Series,
    spec_name: str,
    metadata: dict,
    prediction: dict | None,
    line_comparison: dict | None,
    prediction_error: str | None,
) -> dict:
    actual_strikeouts = float(start_row["strikeouts"])
    predicted_strikeouts = (
        float(prediction["predicted_strikeouts"])
        if prediction is not None and prediction.get("predicted_strikeouts") is not None
        else None
    )
    signed_error = (
        float(predicted_strikeouts - actual_strikeouts)
        if predicted_strikeouts is not None
        else None
    )
    matchup_id = _stable_matchup_id(
        pd.to_datetime(start_row["game_date"]),
        str(start_row["player_name"]),
        str(start_row["batting_team"]),
        bool(start_row["home_start"]),
    )
    feature_row = prediction.get("feature_row", {}) if prediction is not None else {}
    lineup = prediction.get("lineup", {}) if prediction is not None else {}
    actual_bucket = strikeout_bucket(actual_strikeouts)
    predicted_bucket = strikeout_bucket(predicted_strikeouts)
    model_type = str(metadata.get("model_type", DEFAULT_MODEL_TYPE))
    return {
        "matchup_id": matchup_id,
        "row_id": f"{matchup_id}|{spec_name}",
        "game_pk": int(start_row["game_pk"]) if pd.notna(start_row.get("game_pk")) else None,
        "game_date": pd.to_datetime(start_row["game_date"]).strftime("%Y-%m-%d"),
        "cutoff_date": (pd.to_datetime(start_row["game_date"]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        "pitcher": str(start_row["player_name"]),
        "pitcher_id": int(start_row["pitcher"]) if pd.notna(start_row.get("pitcher")) else None,
        "pitcher_team": str(start_row["pitcher_team"]).upper() if pd.notna(start_row.get("pitcher_team")) else None,
        "opponent_team": str(start_row["batting_team"]).upper(),
        "home_start": bool(start_row["home_start"]),
        "actual_strikeouts": actual_strikeouts,
        "predicted_strikeouts": predicted_strikeouts,
        "signed_error": signed_error,
        "abs_error": abs(signed_error) if signed_error is not None else None,
        "squared_error": (signed_error**2) if signed_error is not None else None,
        "actual_bucket": actual_bucket,
        "predicted_bucket": predicted_bucket,
        "bucket_hit": bool(actual_bucket == predicted_bucket) if predicted_bucket is not None else None,
        "spec_name": spec_name,
        "model_type": model_type,
        "model_label": MODEL_CATALOG.get(model_type, {}).get("label", model_type),
        "prediction_error": prediction_error,
        "lineup_status": lineup.get("status"),
        "lineup_source": lineup.get("source"),
        "lineup_message": lineup.get("message"),
        "lineup_is_official": lineup.get("is_official"),
        "official_last_checked_at": lineup.get("official_last_checked_at"),
        "official_last_check_result": lineup.get("official_last_check_result"),
        "lineup_derived_from_game_pk": lineup.get("derived_from_game_pk"),
        "lineup_derived_from_pitcher_hand": lineup.get("derived_from_pitcher_hand"),
        "lineup_replacement_count": lineup.get("replacement_count", 0),
        "lineup_feature_count": lineup.get("lineup_feature_count", 0),
        "used_lineup_features": lineup.get("used_lineup_features", False),
        "feature_snapshot_meta": _feature_snapshot_meta(feature_row),
        "feature_row": feature_row,
        "line_comparison": line_comparison,
        "line_available": bool(line_comparison.get("available")) if line_comparison else False,
        "line": line_comparison.get("line") if line_comparison else None,
        "predicted_side": line_comparison.get("predicted_side") if line_comparison else None,
        "predicted_edge": line_comparison.get("predicted_edge") if line_comparison else None,
        "clear_line_probability": line_comparison.get("clear_line_probability") if line_comparison else None,
        "over_probability": line_comparison.get("over_probability") if line_comparison else None,
        "under_probability": line_comparison.get("under_probability") if line_comparison else None,
        "push_probability": line_comparison.get("push_probability") if line_comparison else None,
        "fair_over_price": line_comparison.get("fair_over_price") if line_comparison else None,
        "fair_under_price": line_comparison.get("fair_under_price") if line_comparison else None,
        "best_over_price": line_comparison.get("best_over_price") if line_comparison else None,
        "best_under_price": line_comparison.get("best_under_price") if line_comparison else None,
        "market_over_probability": line_comparison.get("market_over_probability") if line_comparison else None,
        "market_under_probability": line_comparison.get("market_under_probability") if line_comparison else None,
        "over_expected_value": line_comparison.get("over_expected_value") if line_comparison else None,
        "under_expected_value": line_comparison.get("under_expected_value") if line_comparison else None,
        "recommended_bet_side": line_comparison.get("recommended_bet_side") if line_comparison else None,
        "recommended_bet_price": line_comparison.get("recommended_bet_price") if line_comparison else None,
        "recommended_bet_ev": line_comparison.get("recommended_bet_ev") if line_comparison else None,
        "actual_over_hit": line_comparison.get("actual_over_hit") if line_comparison else None,
        "actual_side": line_comparison.get("actual_side") if line_comparison else None,
        "ats_outcome": line_comparison.get("ats_outcome") if line_comparison else None,
        "recommended_bet_outcome": line_comparison.get("recommended_bet_outcome") if line_comparison else None,
        "recommended_bet_roi": line_comparison.get("recommended_bet_roi") if line_comparison else None,
        "lookup_mode": line_comparison.get("lookup_mode") if line_comparison else None,
        "realized_edge": (
            float(actual_strikeouts) - float(line_comparison["line"])
            if line_comparison and line_comparison.get("line") is not None
            else None
        ),
        "model_metrics": metadata.get("metrics", {}),
    }


def _summarize_metrics(frame: pd.DataFrame) -> dict[str, object]:
    total_rows = int(len(frame))
    valid = frame[frame["predicted_strikeouts"].notna()].copy()
    failures = int(frame["prediction_error"].notna().sum()) if "prediction_error" in frame.columns else total_rows - len(valid)
    summary: dict[str, object] = {
        "total_rows": total_rows,
        "completed_predictions": int(len(valid)),
        "prediction_failures": failures,
        "mae": None,
        "rmse": None,
        "r2": None,
        "mean_signed_error": None,
        "bucket_accuracy": None,
        "line_coverage": 0.0,
        "line_available_rows": 0,
        "graded_bets": 0,
        "wins": 0,
        "losses": 0,
        "pushes": 0,
        "win_rate": None,
        "avg_predicted_edge": None,
        "market_rows": 0,
        "market_calibration_rows": 0,
        "market_brier_score": None,
        "market_log_loss": None,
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
        "market_calibration_buckets": [],
    }
    if valid.empty:
        return summary

    y_true = valid["actual_strikeouts"].astype(float)
    y_pred = valid["predicted_strikeouts"].astype(float)
    summary["mae"] = float(mean_absolute_error(y_true, y_pred))
    summary["rmse"] = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    summary["r2"] = float(r2_score(y_true, y_pred)) if len(valid) >= 2 else None
    summary["mean_signed_error"] = float(valid["signed_error"].mean())
    bucket_hits = valid["bucket_hit"].dropna()
    summary["bucket_accuracy"] = float(bucket_hits.mean()) if not bucket_hits.empty else None

    line_rows = valid[valid["line_available"].fillna(False)].copy()
    summary["line_available_rows"] = int(len(line_rows))
    summary["line_coverage"] = float(len(line_rows) / len(valid)) if len(valid) else 0.0
    if line_rows.empty:
        return summary

    wins = int((line_rows["ats_outcome"] == "win").sum())
    losses = int((line_rows["ats_outcome"] == "loss").sum())
    pushes = int((line_rows["ats_outcome"] == "push").sum())
    graded = wins + losses
    summary.update(
        {
            "graded_bets": graded,
            "wins": wins,
            "losses": losses,
            "pushes": pushes,
            "win_rate": float(wins / graded) if graded else None,
            "avg_predicted_edge": float(line_rows["predicted_edge"].dropna().mean())
            if line_rows["predicted_edge"].notna().any()
            else None,
        }
    )
    market_summary = summarize_market_frame(line_rows.reset_index(drop=True))
    summary.update(
        {
            "market_rows": int(market_summary["market_rows"]),
            "market_calibration_rows": int(market_summary["calibration_rows"]),
            "market_brier_score": market_summary["brier_score"],
            "market_log_loss": market_summary["log_loss"],
            "avg_over_probability": market_summary["avg_over_probability"],
            "actual_over_rate": market_summary["actual_over_rate"],
            "positive_ev_rows": int(market_summary["positive_ev_rows"]),
            "avg_over_ev": market_summary["avg_over_ev"],
            "avg_under_ev": market_summary["avg_under_ev"],
            "recommended_bets": int(market_summary["recommended_bets"]),
            "recommended_pending": int(market_summary["recommended_pending"]),
            "recommended_wins": int(market_summary["recommended_wins"]),
            "recommended_losses": int(market_summary["recommended_losses"]),
            "recommended_pushes": int(market_summary["recommended_pushes"]),
            "recommended_win_rate": market_summary["recommended_win_rate"],
            "recommended_roi": market_summary["recommended_roi"],
            "avg_recommended_ev": market_summary["avg_recommended_ev"],
            "avg_realized_edge": market_summary["avg_realized_edge"],
            "market_calibration_buckets": market_summary["calibration_buckets"],
        }
    )
    return summary


def _group_summary(frame: pd.DataFrame, keys: Sequence[str]) -> list[dict]:
    if frame.empty:
        return []
    rows: list[dict] = []
    grouped = frame.groupby(list(keys), dropna=False, sort=True)
    for group_key, group_frame in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        entry = {key: value for key, value in zip(keys, group_key, strict=True)}
        entry.update(_summarize_metrics(group_frame.reset_index(drop=True)))
        rows.append(entry)
    rows.sort(key=lambda item: (-int(item["completed_predictions"]), str(tuple(item.get(key) for key in keys))))
    return rows


def build_backtest_summary(rows: list[dict]) -> dict[str, object]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        empty = _summarize_metrics(frame)
        return {
            "overall": empty,
            "by_spec": [],
            "by_opponent_team": [],
            "by_pitcher_team": [],
            "by_pitcher": [],
            "by_game_date": [],
        }
    return {
        "overall": _summarize_metrics(frame),
        "by_spec": _group_summary(frame, ["spec_name"]),
        "by_opponent_team": _group_summary(frame, ["spec_name", "opponent_team"]),
        "by_pitcher_team": _group_summary(frame, ["spec_name", "pitcher_team"]),
        "by_pitcher": _group_summary(frame, ["spec_name", "pitcher"]),
        "by_game_date": _group_summary(frame, ["spec_name", "game_date"]),
    }


def run_historical_backtest(
    *,
    starts: pd.DataFrame,
    model_bundles: dict[str, tuple[object, dict]],
    selected_spec_names: list[str],
    date_from: pd.Timestamp,
    date_to: pd.Timestamp,
    pitcher: str | None = None,
    opponent_team: str | None = None,
    compare_to_line: bool = False,
) -> dict[str, object]:
    candidates = _backtest_candidates(
        starts=starts,
        date_from=date_from,
        date_to=date_to,
        pitcher=pitcher,
        opponent_team=opponent_team,
    )
    rows: list[dict] = []
    for candidate in candidates.itertuples(index=False):
        candidate_series = pd.Series(candidate._asdict())
        cutoff_date = pd.to_datetime(candidate_series["game_date"]) - pd.Timedelta(days=1)
        line_context = None
        if compare_to_line:
            line_context = build_matchup_line_context(
                starts=starts,
                pitcher=str(candidate_series["player_name"]),
                opponent_team=str(candidate_series["batting_team"]),
                game_date=pd.to_datetime(candidate_series["game_date"]),
                home_start=bool(candidate_series["home_start"]),
                refresh_live=False,
                pitcher_team=str(candidate_series["pitcher_team"]),
            )
        for spec_name in selected_spec_names:
            if spec_name not in model_bundles:
                raise KeyError(f"Model bundle for saved spec '{spec_name}' was not loaded.")
            model, metadata = model_bundles[spec_name]
            prediction_error: str | None = None
            prediction: dict | None = None
            line_comparison = None
            try:
                prediction = predict_matchup(
                    starts=starts,
                    model=model,
                    metadata=metadata,
                    pitcher=str(candidate_series["player_name"]),
                    opponent_team=str(candidate_series["batting_team"]),
                    cutoff_date=cutoff_date,
                    home_start=1 if bool(candidate_series["home_start"]) else 0,
                    matchup_date=pd.to_datetime(candidate_series["game_date"]),
                    pitcher_team=(
                        str(candidate_series["pitcher_team"])
                        if pd.notna(candidate_series.get("pitcher_team"))
                        else None
                    ),
                    pitcher_hand=(
                        str(candidate_series["p_throws"])
                        if pd.notna(candidate_series.get("p_throws"))
                        else None
                    ),
                )
                if compare_to_line and line_context is not None:
                    line_comparison = line_context_to_comparison(
                        line_context=line_context,
                        predicted_strikeouts=float(prediction["predicted_strikeouts"]),
                        game_date=pd.to_datetime(candidate_series["game_date"]),
                    )
            except Exception as exc:  # noqa: BLE001
                prediction_error = str(exc)
            rows.append(
                _prediction_record(
                    start_row=candidate_series,
                    spec_name=spec_name,
                    metadata=metadata,
                    prediction=prediction,
                    line_comparison=line_comparison,
                    prediction_error=prediction_error,
                )
            )

    normalized_from = pd.to_datetime(date_from).normalize()
    normalized_to = pd.to_datetime(date_to).normalize()
    summary = build_backtest_summary(rows)
    return {
        "generated_at": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "requested_date_from": normalized_from.strftime("%Y-%m-%d"),
        "requested_date_to": normalized_to.strftime("%Y-%m-%d"),
        "selected_spec_names": list(selected_spec_names),
        "filters": {
            "pitcher": (resolve_pitcher_name(starts, pitcher) if pitcher else None),
            "opponent_team": (normalize_team_code(opponent_team) if opponent_team else None),
            "compare_to_line": bool(compare_to_line),
        },
        "row_count": len(rows),
        "matchup_count": int(len(candidates)),
        "rows": rows,
        "summary": summary,
    }
