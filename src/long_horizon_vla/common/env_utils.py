import os
from functools import cache, lru_cache
from pathlib import Path

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).parents[3]
# Set by the evaluation entries: an evaluation is
# configured by its arguments and environment only, never by a .env file
# left in the code tree. Child processes inherit it.
IGNORE_DOTENV = "MOMANIP_IGNORE_DOTENV"


@cache
def _env_file_values() -> dict:
    if os.environ.get(IGNORE_DOTENV) == "1":
        return {}
    return dotenv_values(REPO_ROOT / ".env")


def get_env(key: str) -> str | None:
    env_value = os.getenv(key)
    if env_value:
        return env_value

    file_value = _env_file_values().get(key)
    if file_value:
        return file_value

    return None
