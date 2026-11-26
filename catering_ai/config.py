import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')
DATA = ROOT / 'data'


def enabled(name: str) -> bool:
    return os.getenv(name, 'false').lower() in {'true', '1', 'yes'}


def openai_client():
    if not os.getenv('OPENAI_API_KEY'):
        raise RuntimeError('USE_OPENAI is enabled but OPENAI_API_KEY is missing.')
    from openai import OpenAI
    return OpenAI(timeout=20, max_retries=1)
