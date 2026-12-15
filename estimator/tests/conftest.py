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
