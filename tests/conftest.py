"""Shared helpers for the tests."""

import pytest

from config import MAP_SEED, load_map
from environment.state import GameState


@pytest.fixture
def game():
    """A fresh game on the project map."""
    routes, obstacles = load_map()
    return GameState(routes, obstacles, seed=MAP_SEED)
