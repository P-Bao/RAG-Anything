"""Shared pytest fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _no_query_rewrite_env(monkeypatch):
    """Keep retrieval tests hermetic: a repo ``.env`` with QUERY_REWRITE=1 (loaded by
    ``uv run``) must not make them call the real Qwen or switch fusion."""
    for name in (
        "QUERY_REWRITE",
        "RERANK_FUSION",
        "REWRITE_LLM_BASE_URL",
        "REWRITE_LLM_MODEL",
        "REWRITE_LLM_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
