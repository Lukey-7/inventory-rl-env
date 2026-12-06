import numpy as np

from inventory_rl.env import InventoryEnv
from inventory_rl.policies import ppo_policy, run_episode


def test_learner_sees_the_horizon_as_terminal():
    from train import make_train_env

    venv = make_train_env("easy", seed=0, n_envs=1)
    venv.reset()
    horizon = InventoryEnv("easy").cfg.horizon
    for t in range(1, horizon + 1):
        _, _, dones, infos = venv.step(np.array([0]))
        assert dones[0] == (t == horizon)
    # SB3 bootstraps from the final state only when this flag is set; past the last day there is no future.
    assert infos[0]["TimeLimit.truncated"] is False
    assert "terminal_observation" in infos[0]


def test_short_training_run_end_to_end(tmp_path):
    from train import train

    for sub in ("models", "curves"):
        (tmp_path / sub).mkdir()
    train("easy", steps=256, seed=0, out=tmp_path)  # one rollout (4 envs x 512 steps), a few seconds
    assert (tmp_path / "curves" / "easy_seed0.csv").read_text().startswith("timesteps,")
    ret = run_episode(InventoryEnv("easy"), ppo_policy("easy", 0, tmp_path / "models"), seed=1000)
    assert np.isfinite(ret) and ret < 0
