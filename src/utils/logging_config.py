"""
Configure application-wide logging for the ML pipeline.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler

from src.utils import config

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

# Handler names let us detect OUR handlers, not just "any handler on the root logger".
_CONSOLE_HANDLER_NAME = "churn_console"
_FILE_HANDLER_NAME = "churn_file"

# Third-party loggers that are very chatty at INFO level (MLflow's SQLite
# migrations log through alembic, for example).
_NOISY_LOGGERS = ("alembic", "matplotlib", "urllib3")

_MAX_LOG_BYTES = 5_000_000
_BACKUP_COUNT = 3


def setup_logging(level: int = logging.INFO, log_to_file: bool = True) -> None:
    """Configure console and (optionally) rotating file logging.

    Safe to call several times: handlers created by this function are
    never added twice. The requested level is always applied, even if
    another library has already configured the root logger.

    Args:
        level: Minimum severity level for log messages.
            Defaults to logging.INFO.
        log_to_file: Also write logs to ``config.LOG_FILE``. Set to False
            when only console output is wanted (e.g. in a container).
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    existing = {handler.get_name() for handler in root_logger.handlers}
    formatter = logging.Formatter(LOG_FORMAT)

    if _CONSOLE_HANDLER_NAME not in existing:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.set_name(_CONSOLE_HANDLER_NAME)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    if log_to_file and _FILE_HANDLER_NAME not in existing:
        config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            config.LOG_FILE,
            maxBytes=_MAX_LOG_BYTES,
            backupCount=_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.set_name(_FILE_HANDLER_NAME)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)