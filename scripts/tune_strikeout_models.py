from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from k_machine.config import DEFAULT_MODEL_TYPE, OUTPUT_DIR, model_artifact_paths
from k_machine.data.io import ensure_model_dir, load_starter_table
from k_machine.models.optimization import run_model_search
from k_machine.models.training import save_trained_model
from k_machine.tuning.specs import available_feature_names, save_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a broader feature-subset and hyperparameter search for the strikeout models."
    )
    parser.add_argument(
        "--cutoff-date",
        default=None,
        help="Optional YYYY-MM-DD training cutoff. Defaults to the latest date in the starter table.",
    )
    parser.add_argument(
        "--training-window",
        default="all_available",
        help="Training horizon preset, for example all_available, this_season, last_2_months, or last_2_years.",
    )
    parser.add_argument(
        "--model-type",
        dest="model_types",
        action="append",
        help="Model type to include. Repeat the flag to include multiple model types. Defaults to hist_gradient_boosting_poisson.",
    )
    parser.add_argument(
        "--subset-size",
        dest="subset_sizes",
        type=int,
        action="append",
        help="Top-N feature subset size to evaluate from the ranking methods. Repeat the flag for multiple sizes.",
    )
    parser.add_argument(
        "--max-feature-subsets",
        type=int,
        default=None,
        help="Optional cap on how many feature subsets to evaluate after ranking.",
    )
    parser.add_argument(
        "--decay-days",
        dest="decay_days",
        type=float,
        action="append",
        help="Exponential recency decay constant in days for training sample weights. Repeat to search multiple schedules.",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="Time-based holdout fraction.",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=4,
        help="Number of TimeSeriesSplit folds to use inside the search loop.",
    )
    parser.add_argument(
        "--output-path",
        default=str(OUTPUT_DIR / "model_search.json"),
        help="Where to write the JSON search report.",
    )
    parser.add_argument(
        "--persist-best",
        action="store_true",
        help="Persist the best-scoring model and metadata to the standard model artifact paths.",
    )
    parser.add_argument(
        "--save-spec",
        default=None,
        help="Optional feature-spec name to save for the best search result.",
    )
    parser.add_argument(
        "--overwrite-spec",
        action="store_true",
        help="Overwrite the named feature spec if it already exists.",
    )
    parser.add_argument(
        "--all-features",
        action="store_true",
        help="Use the full feature catalog. This is the default behavior and can be left unset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_model_dir()
    starts = load_starter_table()
    cutoff_date = pd.to_datetime(args.cutoff_date) if args.cutoff_date else starts["game_date"].max()
    feature_pool = sorted(available_feature_names())
    model_types = args.model_types or [DEFAULT_MODEL_TYPE]
    subset_sizes = args.subset_sizes or [12, 20, 30]
    decay_days = args.decay_days or [90.0]

    search = run_model_search(
        starts=starts,
        training_cutoff=cutoff_date,
        training_window=args.training_window,
        model_types=model_types,
        selected_features=feature_pool,
        subset_sizes=subset_sizes,
        decay_constant_days=decay_days,
        test_fraction=args.test_fraction,
        cv_splits=args.cv_splits,
        max_feature_subsets=args.max_feature_subsets,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_result": search.best_result,
        "leaderboard": search.leaderboard,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="ascii")

    if args.persist_best:
        model_path, metadata_path = model_artifact_paths(str(search.best_result["model_type"]))
        save_trained_model(
            model=search.best_model,
            selected_features=list(search.best_result["features"]),
            training_window=args.training_window,
            model_type=str(search.best_result["model_type"]),
            model_params=dict(search.best_result["model_params"]),
            metrics=dict(search.best_result),
            model_path=model_path,
            metadata_path=metadata_path,
        )

    if args.save_spec:
        save_spec(
            name=args.save_spec,
            features=list(search.best_result["features"]),
            training_window=args.training_window,
            model_type=str(search.best_result["model_type"]),
            model_params=dict(search.best_result["model_params"]),
            decay_constant_days=float(search.best_result.get("decay_constant_days", 90.0)),
            overwrite=args.overwrite_spec,
            metrics=dict(search.best_result),
            notes="Saved from the model search workflow.",
        )

    print(json.dumps(payload, indent=2))
    print(f"Saved model search report to {output_path}")


if __name__ == "__main__":
    main()
