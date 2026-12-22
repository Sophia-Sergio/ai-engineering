import pytest

from app.config import settings
from app.services.cache import get_cache


@pytest.fixture(autouse=True)
def cache_off_by_default(monkeypatch):
    """Tests that are not about the cache must not share answers through it."""
    monkeypatch.setattr(settings, "cache_enabled", False)
    get_cache.cache_clear()
    yield
    get_cache.cache_clear()


@pytest.fixture(autouse=True)
def no_external_checks(monkeypatch):
    """Tests never reach OpenAI or Redis unless they switch a check on with a fake."""
    monkeypatch.setattr(settings, "moderation_enabled", False)
    monkeypatch.setattr(settings, "judge_mode", "off")
    monkeypatch.setattr(settings, "guardrails_mode", "block")
    monkeypatch.setattr(settings, "semantic_cache_enabled", False)
