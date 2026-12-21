import os
from typing import Optional

_langfuse_client = None


def get_langfuse():
    """Mengembalikan client Langfuse jika API key sudah diset; selain itu None (graceful no-op)."""
    global _langfuse_client
    if _langfuse_client is not None:
        return _langfuse_client

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    host = os.getenv("LANGFUSE_HOST", "http://langfuse:3000").strip()

    if not public_key or not secret_key:
        return None

    try:
        from langfuse import Langfuse

        _langfuse_client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
        )
        return _langfuse_client
    except Exception:
        return None
