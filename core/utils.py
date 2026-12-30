import functools
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
import requests
import config
from time import monotonic
from typing import Optional, Tuple, Union


logger = logging.getLogger(__name__)


# Color Percentage Calculation
def get_color_for_percentage(percent: Union[int, float]) -> str:
    """Returns an ANSI color code based on a percentage value."""
    if not isinstance(percent, (int, float)):
        return config.COLOR_RESET

    if percent <= 70:
        return config.COLOR_GREEN
    elif 70 < percent <= 80:
        return config.COLOR_YELLOW
    else:
        return config.COLOR_RED


@functools.lru_cache(maxsize=1)
def _available_models(period: int) -> frozenset[str]:
    """Share a successful Ollama inventory within a 30-second interval."""
    response = requests.get("http://localhost:11434/api/tags", timeout=config.TIMEOUT_SECONDS)
    response.raise_for_status()
    return frozenset(model["name"] for model in response.json()["models"])


def check_ollama_model_availability(model_name: str, fallback_model: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """Only chat callers supply a fallback. Embedding models must match exactly."""
    try:
        available = _available_models(int(monotonic() // 30))
    except requests.exceptions.Timeout:
        error = "Ollama server connection timed out."
    except requests.exceptions.ConnectionError:
        error = "Could not connect to Ollama server. Please ensure Ollama is running."
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        error = f"Could not read the Ollama model list ({type(exc).__name__})."
    else:
        if model_name in available:
            return model_name, None
        if fallback_model:
            for candidate in (fallback_model, "llama2:7b-chat", "mistral:instruct"):
                if candidate in available:
                    logger.warning("Model %s unavailable. Using %s.", model_name, candidate)
                    return candidate, None
        error = f"Ollama model {model_name} is unavailable."
    logger.error(error)
    return "", error


def read_only_db(path):
    """Close on every exit path and never create a missing dashboard database."""
    uri = Path(path).absolute().as_uri() + "?mode=ro"
    return closing(sqlite3.connect(uri, uri=True, timeout=1.0))


def send_to_policy_gate(payload: dict) -> dict:
    """Connects to the Policy Gate Unix socket and executes the secure transaction."""
    from core.gate_client import request_gate

    return request_gate(
        payload.get("action"),
        {k: v for k, v in payload.items() if k not in ("action", "capability_token")},
        payload.get("capability_token"),
        timeout=5.0,
    )
