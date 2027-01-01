import logging
from pathlib import Path

from rich.logging import RichHandler


_MANAGED_HANDLER_ATTR = "_lhvla_managed_handler"


def _build_log_subject(record: logging.LogRecord) -> str:
    if record.name != "root":
        return record.name.rsplit(".", maxsplit=1)[-1]

    if record.module != "__init__":
        return record.module

    return Path(record.pathname).parent.name


class _LogSubjectFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.log_subject = _build_log_subject(record)
        return True


def _create_rich_handler(level: int) -> RichHandler:
    handler = RichHandler(
        rich_tracebacks=False,
        show_time=True,
        show_level=True,
        show_path=False,
    )
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter("%(log_subject)s | %(message)s"))
    handler.addFilter(_LogSubjectFilter())
    setattr(handler, _MANAGED_HANDLER_ATTR, True)
    return handler


def _remove_managed_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if getattr(handler, _MANAGED_HANDLER_ATTR, False):
            logger.removeHandler(handler)


def _configure_root_logger() -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.WARNING)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
    root_logger.addHandler(_create_rich_handler(logging.WARNING))


def setup_logger(name, level=logging.INFO, extra: dict | None = None):
    """setup_logger should only be used at leave node, which means the file will not be
    imported by other files. Otherwise, the log format will influence the downstream
    applications """
    extra = {} if extra is None else extra
    logger = logging.getLogger(name)
    _configure_root_logger()
    logging.getLogger("long_horizon_vla").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("PIL.PngImagePlugin").setLevel(logging.WARNING)

    for k, v in extra.items():
        logging.getLogger(k).setLevel(
            v if isinstance(v, int) else logging.getLevelNamesMapping()[v]
        )

    logging.getLogger(name).setLevel(
        level if isinstance(level, int) else logging.getLevelNamesMapping()[level]
    )
    _remove_managed_handlers(logger)
    logger.addHandler(_create_rich_handler(logger.level))
    logger.propagate = False
    return logger
