"""Shared test fixtures."""

import pytest

from minibrain import tiers


@pytest.fixture(autouse=True)
def _fresh_tier_registry():
    """load_registry() is cached per process; every test starts (and ends) with a cold cache."""
    tiers.reset_registry_cache()
    yield
    tiers.reset_registry_cache()
