import os
from functools import lru_cache
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
STREAMLIT_SECRETS = ROOT / ".streamlit" / "secrets.toml"


@lru_cache(maxsize=1)
def _env_file_values() -> dict[str, str]:
    if not ENV_FILE.exists():
        return {}

    values = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


@lru_cache(maxsize=1)
def _file_secrets() -> dict:
    if not STREAMLIT_SECRETS.exists():
        return {}
    with STREAMLIT_SECRETS.open("rb") as f:
        return tomllib.load(f)


def get_secret(name: str, default: str | None = None) -> str | None:
    return os.getenv(name) or _env_file_values().get(name) or _file_secrets().get(name, default)


def require_secret(name: str) -> str:
    value = get_secret(name)
    if not value:
        raise RuntimeError(
            f"Missing {name}. Set it in .env, as an environment variable, or in .streamlit/secrets.toml."
        )
    return value
