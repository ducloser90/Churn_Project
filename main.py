import logging
import src.utils.config as config
from src.data.load_data import load_data
from src.data.validate_data import validate_data
from src.data.clean import clean_data
from src.data.split_data import split_data
from src.models.train import train_model
from src.models.evaluate import evaluate, best_threshold, risk_bands
from src.models.explain import build_background
from src.utils.exp_tracking import log_run
from src.models.tune import tune
from src.models.save_model import save_model

log = logging.getLogger(__name__)


def main(n_trials: int = config.N_TUNING_TRIALS, params: dict | None = None):
    """Run the full pipeline: validate -> clean -> split -> train -> tune -> save.

    Args:
        n_trials: Number of Optuna trials (ignored if ``params`` is given).
        params: Known hyperparameters (e.g. ``models_eda/best_params.json``).
            When given, the search is skipped and these are used directly.
            Useful because Optuna's best trial can differ from one machine
            to another, even with a fixed seed.
    """
    # raw CSV -> validate (raw names) -> clean (notebook 01) -> split (notebook 02)
    df = clean_data(validate_data(load_data()))
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)

    # baseline: untuned balanced Random Forest at the default 0.5 threshold
    # (notebook 07), for comparison only
    base = train_model(X_tr, y_tr)
    base_m = evaluate(base, X_va, y_va, threshold=config.THRESHOLD, split="val-baseline@0.5")
    log_run("baseline", config.BASE_PARAMS, base_m)

    # tuning (notebook 08) -> retrain on TRAIN with the best params
    if params is None:
        best_params = tune(X_tr, y_tr, X_va, y_va, n_trials)
    else:
        best_params = dict(params)
        log.info("Skipping tuning, using fixed hyperparameters: %s", best_params)
    final = train_model(X_tr, y_tr, best_params)

    # choose the decision threshold on VALIDATION data only (never on test)
    # (notebook 09)
    p_va = final.predict_proba(X_va)[:, 1]
    thr = best_threshold(p_va, y_va)
    log.info("Chosen decision threshold = %.2f", thr)

    # evaluate validation and the untouched test set with that same threshold
    # (notebook 10)
    val_m = evaluate(final, X_va, y_va, threshold=thr, split="val-tuned")
    test_m = evaluate(final, X_te, y_te, threshold=thr, split="test")
    log_run(
        "tuned",
        {**best_params, "threshold": thr},
        {**val_m, **{f"test_{k}": v for k, v in test_m.items()}},
    )

    # risk bands: observed churn per score band on the test set (notebook 11)
    bands = risk_bands(final.predict_proba(X_te)[:, 1], y_te)

    # save pipeline + threshold + data needed to explain predictions
    save_model(
        final,
        {"baseline_val": base_m, "tuned_val": val_m, "test": test_m},
        best_params, thr,
        background=build_background(X_tr),
        bands=bands,
    )
