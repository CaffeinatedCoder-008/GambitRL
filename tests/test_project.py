"""Checks on the project as a whole: the settings that used to be copied around."""

import re
from pathlib import Path

from agents.baselines import ALL_BASELINES
from agents.learned import make_learned_shield
from config import EVAL_SEED_START, PROJECT_ROOT, TRAIN_SEED_STRIDE, MAP_SEED
from experiments.evaluation import evaluate, run_episode


def python_files():
    for path in PROJECT_ROOT.rglob("*.py"):
        if ".git" not in path.parts and "tests" not in path.parts:
            yield path


def test_only_config_chooses_the_map():
    """The map seed bug (agents trained on 44, tested on 42 or 0) must not come back."""
    allowed = {"config.py", "map_generator.py"}
    for path in python_files():
        if path.name in allowed:
            continue
        text = path.read_text()
        assert "generate_map(" not in text, f"{path} builds a map itself; use config.load_map()"
        assert not re.search(r"^\s*MAP_SEED\s*=", text, re.M), f"{path} defines its own MAP_SEED"


def test_evaluation_seeds_never_overlap_training_seeds():
    # Training game n of seed s is  s * stride + n  with n < stride. Allow up to 100 seeds (0-99).
    highest_training_game = 99 * TRAIN_SEED_STRIDE + (TRAIN_SEED_STRIDE - 1)
    assert EVAL_SEED_START > highest_training_game


def test_map_seed_is_44():
    assert MAP_SEED == 44


def test_run_episode_is_repeatable():
    shield = ALL_BASELINES["even"]
    from agents.scripted import RandomIntruder
    first = run_episode(shield, RandomIntruder, 123)
    assert run_episode(shield, RandomIntruder, 123) == first


def test_evaluate_reports_consistent_numbers():
    from agents.scripted import RandomIntruder
    stats = evaluate(ALL_BASELINES["random"], RandomIntruder, EVAL_SEED_START, 50)
    assert 0 <= stats["win_rate"] <= 1
    assert abs(stats["std_error"] - (stats["win_rate"] * (1 - stats["win_rate"]) / 50) ** 0.5) < 1e-12


def test_learned_wrapper_ends_the_turn_even_with_an_empty_table(game):
    from environment.state import Phase
    shield = make_learned_shield({})(game, 0)
    shield.play_turn(game)
    assert game.phase == Phase.INTRUDER_DEPLOYMENT
