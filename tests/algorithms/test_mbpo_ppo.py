# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MBPO-PPO learning on real and imagined rollouts of a synthetic VecEnv."""

from __future__ import annotations

import copy
import pathlib
import torch
from tensordict import TensorDict
from typing import ClassVar

import pytest

from rsl_rl.algorithms import MBPOPPO
from rsl_rl.runners import OnPolicyRunner
from tests.algorithms.test_shac import ScalarEnv, ScalarTask


def _cfg(**options: object) -> dict:
    dynamics = {
        "model": {
            "class_name": "RecurrentWorldModel",
            "ensemble_size": 2,
            "rnn_hidden_dim": 8,
            "rnn_num_layers": 1,
            "hidden_dims": (8,),
            "label_hidden_dims": (8,),
        },
        "history_length": 2,
        "window_length": 2,
        "label_lookahead": 1,
        "num_warmup_iterations": 0,
        "num_updates": 1,
        "batch_size": 8,
        "replay_buffer_capacity": 64,
        "eval_trajectory_length": 2,
        "eval_interval": 1,
        "load_path": None,
        "dataset_path": None,
    }
    algorithm = {
        "class_name": "MBPOPPO",
        "task_cfg": {"class_name": ScalarTask},
        "world_model_cfg": {key: options.pop(key, value) for key, value in dynamics.items()},
        "num_imagined_envs": 8,
        "horizon": 3,
        "max_imagined_episode_length": 4,
        "uncertainty_penalty_weight": -0.1,
        "num_learning_epochs": 1,
        "num_mini_batches": 2,
    }
    algorithm.update(options)
    return {
        "algorithm": algorithm,
        "num_steps_per_env": 3,
        "save_interval": 100,
        "multi_gpu": None,
        "obs_groups": {
            **{key: [key] for key in ("state", "goal", "context", "labels")},
            "actor": ["policy", "goal"],
            "critic": ["policy"],
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": (8,),
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0},
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": (8,)},
    }


def _parameters_changed(old: dict, module: torch.nn.Module) -> bool:
    return any(not torch.equal(old[name], value) for name, value in module.named_parameters())


def test_runner_trains_policy_and_world_model_on_real_and_imagined_rollouts() -> None:
    """The standard loop fits the dynamics and updates the policy on real and imagined rollouts."""
    torch.manual_seed(0)
    runner = OnPolicyRunner(ScalarEnv(), _cfg())
    alg: MBPOPPO = runner.alg  # type: ignore
    modules = (alg.actor, alg.critic, alg.dynamics.world_model)
    before = [copy.deepcopy(module.state_dict()) for module in modules]
    runner.learn(3)
    assert all(_parameters_changed(old, module) for old, module in zip(before, modules))

    obs = runner.env.get_observations()
    with torch.inference_mode():
        for _ in range(3):
            obs, rewards, dones, extras = runner.env.step(alg.act(obs))
            alg.process_env_step(obs, rewards, dones, extras)
        alg.compute_returns(obs)
    losses, stats = alg.update()
    assert {"world_model_state", "world_model_bound", "world_model_label", "value", "surrogate"} <= losses.keys()
    assert {"MBPO/imagined_reward", "MBPO/epistemic_uncertainty", "MBPO/autoregressive_error"} <= stats.keys()
    assert all(torch.isfinite(torch.tensor(value)) for value in (losses | stats).values())
    assert stats["MBPO/epistemic_uncertainty"] > 0
    assert alg.storage.step == 0 and alg.imagination_storage.step == 0


def test_world_model_is_fitted_to_episodes_shorter_than_its_windows() -> None:
    """Transitions of episodes that end within the history and forecast window still fit the dynamics."""
    torch.manual_seed(0)
    runner = OnPolicyRunner(ScalarEnv(), _cfg(history_length=4, window_length=4))
    alg: MBPOPPO = runner.alg  # type: ignore
    world_model = copy.deepcopy(alg.dynamics.world_model.state_dict())
    runner.learn(1)
    assert _parameters_changed(world_model, alg.dynamics.world_model)


def test_final_observations_are_required_for_dones_and_every_step_capture() -> None:
    """A done or an every-step flag without final observations cannot record the physical successor."""
    env = ScalarEnv()
    alg: MBPOPPO = OnPolicyRunner(env, _cfg()).alg  # type: ignore
    alg.act(env.get_observations())
    with pytest.raises(ValueError, match="final_obs"):
        alg.process_env_step(env.get_observations(), torch.zeros(4), torch.ones(4), {})
    with pytest.raises(ValueError, match="final_obs"):
        alg.process_env_step(env.get_observations(), torch.zeros(4), torch.zeros(4), {"final_obs_every_step": True})


def test_done_only_final_observations_use_returned_successors() -> None:
    """Without every-step capture, done rows take final observations and pushes stay in the model targets."""
    torch.manual_seed(0)
    env = ScalarEnv(pushes=True, every_step=False)
    alg: MBPOPPO = OnPolicyRunner(env, _cfg(use_real_rollouts=False)).alg  # type: ignore
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(6):
            obs, rewards, dones, extras = env.step(alg.act(obs))
            alg.process_env_step(obs, rewards, dones, extras)
    data = alg.dynamics.storage.transitions[:6]
    done = data["dones"]
    assert not data["window_break"].any() and done.any() and not done.all()
    # the environment moves by 0.2 times the action and pushes every unfinished episode by 10
    increment = data["next_state"] - data["state"] - 0.2 * data["actions"]
    assert torch.allclose(increment[~done], torch.tensor(10.0), atol=1e-4)
    assert torch.allclose(increment[done], torch.tensor(0.0), atol=1e-4)


def test_every_step_final_observations_cut_world_model_windows_at_pushes() -> None:
    """With every-step capture, successors precede pushes, which end the model-fitting windows."""
    torch.manual_seed(0)
    env = ScalarEnv(pushes=True)
    alg: MBPOPPO = OnPolicyRunner(env, _cfg(use_real_rollouts=False)).alg  # type: ignore
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(4):
            obs, rewards, dones, extras = env.step(alg.act(obs))
            alg.process_env_step(obs, rewards, dones, extras)
    data = alg.dynamics.storage.transitions[:4]
    assert data["window_break"].all()
    assert torch.allclose(data["next_state"] - data["state"], 0.2 * data["actions"], atol=1e-4)


class _LookaheadTask(ScalarTask):
    """Fits the event of a step when it occurs within the label look-ahead."""

    lookahead_shapes: ClassVar[list] = []

    def label_targets(self, labels: torch.Tensor) -> torch.Tensor:
        self.lookahead_shapes.append(labels.shape[1:])
        return labels.amax(dim=1)


def test_world_model_fits_label_targets_formed_over_the_lookahead() -> None:
    """The task forms the label targets of a step from its labels and those of the following steps."""
    torch.manual_seed(0)
    runner = OnPolicyRunner(ScalarEnv(), _cfg(label_lookahead=3, task_cfg={"class_name": _LookaheadTask}))
    runner.learn(1)
    assert _LookaheadTask.lookahead_shapes[-1] == (3, 1)


def test_warmup_fits_only_the_world_model_and_frozen_dynamics_train_only_the_policy() -> None:
    """Warmup iterations skip the policy update, and imagination alone updates the policy with frozen dynamics."""
    torch.manual_seed(0)
    runner = OnPolicyRunner(ScalarEnv(), _cfg(num_warmup_iterations=2))
    alg: MBPOPPO = runner.alg  # type: ignore
    actor, world_model = copy.deepcopy(alg.actor.state_dict()), copy.deepcopy(alg.dynamics.world_model.state_dict())
    runner.learn(2)
    assert not _parameters_changed(actor, alg.actor)
    assert _parameters_changed(world_model, alg.dynamics.world_model)

    offline = OnPolicyRunner(ScalarEnv(), _cfg(num_updates=0, use_real_rollouts=False))
    offline.alg.load(alg.save(), {"world_model": True}, True)
    world_model = copy.deepcopy(alg.dynamics.world_model.state_dict())
    offline.learn(3)
    assert _parameters_changed(actor, offline.alg.actor)
    assert not _parameters_changed(world_model, offline.alg.dynamics.world_model)  # type: ignore


def test_checkpoint_provides_only_the_policy_when_the_world_model_has_another_source(tmp_path: pathlib.Path) -> None:
    """A checkpoint provides only the policy when the world model has its own checkpoint or starts from scratch."""
    torch.manual_seed(0)
    model_source: MBPOPPO = OnPolicyRunner(ScalarEnv(), _cfg()).alg  # type: ignore
    torch.save(model_source.save(), tmp_path / "model.pt")
    policy_source: MBPOPPO = OnPolicyRunner(ScalarEnv(), _cfg()).alg  # type: ignore
    alg: MBPOPPO = OnPolicyRunner(ScalarEnv(), _cfg(load_path=str(tmp_path / "model.pt"))).alg  # type: ignore
    alg.load(policy_source.save(), None, True)
    assert not _parameters_changed(model_source.dynamics.world_model.state_dict(), alg.dynamics.world_model)
    assert _parameters_changed(policy_source.dynamics.world_model.state_dict(), alg.dynamics.world_model)
    assert not _parameters_changed(policy_source.actor.state_dict(), alg.actor)

    alg = OnPolicyRunner(ScalarEnv(), _cfg(load_world_model=False)).alg  # type: ignore
    world_model = copy.deepcopy(alg.dynamics.world_model.state_dict())
    alg.load(policy_source.save(), None, True)
    assert not _parameters_changed(world_model, alg.dynamics.world_model)
    assert not _parameters_changed(policy_source.actor.state_dict(), alg.actor)


def test_dataset_is_combined_with_the_experience_in_replay() -> None:
    """A dataset is in replay before the first step and after loading a checkpoint, ahead of the experience."""

    class DatasetTask(ScalarTask):
        def load_dataset(self, path: str) -> TensorDict:
            names = ("state", "goal", "context", "actions", "next_state", "labels")
            dataset = {name: torch.full((9, 1), 2.0) for name in names}
            return TensorDict({**dataset, "dones": torch.zeros(9, dtype=torch.bool)}, batch_size=[9])

    torch.manual_seed(0)
    runner = OnPolicyRunner(ScalarEnv(), _cfg(task_cfg={"class_name": DatasetTask}, dataset_path="dataset"))
    alg: MBPOPPO = runner.alg  # type: ignore
    storage = alg.dynamics.storage
    assert storage.num_steps == 2
    assert torch.equal(storage.transitions["state"][:2], torch.full((2, 4, 1), 2.0))
    assert storage.transitions["dones"][:2].tolist() == [[False] * 4, [True] * 4]
    alg.load(alg.save(), None, True)
    assert storage.num_steps == 2
    world_model = copy.deepcopy(alg.dynamics.world_model.state_dict())
    runner.learn(1)
    assert storage.num_steps == 5
    assert torch.equal(storage.transitions["state"][:2], torch.full((2, 4, 1), 2.0))
    assert _parameters_changed(world_model, alg.dynamics.world_model)


def test_checkpoint_provides_only_the_world_model_when_the_policy_is_not_loaded() -> None:
    """A checkpoint provides only the world model and no training state when ``load_policy`` is disabled."""
    torch.manual_seed(0)
    source: MBPOPPO = OnPolicyRunner(ScalarEnv(), _cfg()).alg  # type: ignore
    alg: MBPOPPO = OnPolicyRunner(ScalarEnv(), _cfg(load_policy=False)).alg  # type: ignore
    actor = copy.deepcopy(alg.actor.state_dict())
    assert not alg.load(source.save(), None, True)
    assert not _parameters_changed(source.dynamics.world_model.state_dict(), alg.dynamics.world_model)
    assert not _parameters_changed(actor, alg.actor)
