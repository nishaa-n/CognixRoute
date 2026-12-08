"""Project-relative configuration loading. Never discovers or prints other keys."""
import os
from pathlib import Path
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def env_path():
    configured = os.getenv('NEUROROUTE_ENV_FILE')
    path = Path(configured).expanduser() if configured else PROJECT_ROOT / '.env'
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_environment(path=None):
    path = Path(path) if path is not None else env_path()
    values = dotenv_values(path) if path.is_file() else {}
    for name, value in values.items():
        if value is None:
            continue
        # A newly extracted template must not erase a working shell credential.
        if name in ('GEMINI_API_KEY','GROQ_API_KEY','OPENROUTER_API_KEY') and not value.strip() and os.getenv(name, '').strip():
            continue
        os.environ[name] = value
    return {
        'env_file': str(path), 'env_exists': path.is_file(),
        'key_configured': bool(os.getenv('GEMINI_API_KEY', '').strip()),
        'key_source': str(path) if (values.get('GEMINI_API_KEY') or '').strip() else
                      'process environment' if os.getenv('GEMINI_API_KEY', '').strip() else 'not configured',
    }
