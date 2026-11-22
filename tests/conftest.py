"""Shared fixtures: small synthetic caches built from the factories in this directory."""

import pytest
from cache_workspace import build_workspace
from tiny_cache import build_tiny_cache


@pytest.fixture
def cache(tmp_path):
    """A 64 px, 3-sample cache written by hand (see tiny_cache.py)."""
    return build_tiny_cache(tmp_path)


@pytest.fixture
def workspace(tmp_path):
    """Synthetic frames, annotations, manifest and PreprocessConfig (see cache_workspace.py)."""
    return build_workspace(tmp_path)
