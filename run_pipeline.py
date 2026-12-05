import argparse
import json
from pathlib import Path

from main import main
from src.utils.logging_config import setup_logging
import src.utils.config as config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train, tune and save the churn model."
    )
    parser.add_argument("--trials", type=int, default=config.N_TUNING_TRIALS)
    parser.add_argument(
        "--params",
        type=Path,
        default=None,
        help="JSON file with known hyperparameters (e.g. "
        "models_eda/best_params.json). Skips the Optuna search.",
    )
    args = parser.parse_args()

    setup_logging()
    main(
        args.trials,
        json.loads(args.params.read_text()) if args.params else None,
    )
