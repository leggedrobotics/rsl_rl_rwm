# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn
import warnings
from collections.abc import Generator
from tensordict import TensorDict
from typing import Any

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.env.differentiable_task import DifferentiableTask, concatenate_observation_set
from rsl_rl.extensions import resolve_symmetry_config
from rsl_rl.extensions.recurrent_dynamics import RecurrentDynamics, RecurrentRolloutState
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_class, resolve_obs_groups


class MBPOPPO(PPO):
    """Model-Based Policy Optimization with PPO.

    The algorithm fits recurrent ensemble dynamics to simulator experience and optimizes the policy with PPO on
    simulator rollouts and on rollouts imagined with the learned dynamics. Imagined episodes persist across updates,
    restart from replayed states and are penalized by the epistemic uncertainty of the dynamics.

    References:
        - Janner et al. "When to Trust Your Model: Model-Based Policy Optimization." NeurIPS (2019).
        - Li et al. "Robotic World Model: A Neural Network Simulator for Robust Policy Optimization in Robotics."
          arXiv preprint arXiv:2501.10100 (2025).
        - Li et al. "Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on
          Real Robots." arXiv preprint arXiv:2504.16680 (2025).
    """

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        task: DifferentiableTask,
        obs_groups: dict[str, list[str]],
        dynamics: RecurrentDynamics,
        imagination_storage: RolloutStorage | None = None,
        # Imagination parameters
        max_imagined_episode_length: int = 256,
        uncertainty_penalty_weight: float = 0.0,
        use_real_rollouts: bool = True,
        # World model optimizer parameters
        world_model_learning_rate: float = 1e-3,
        world_model_weight_decay: float = 0.0,
        # Checkpoint parameters
        load_policy: bool = True,
        load_world_model: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialize PPO with learned dynamics and an optional storage for imagined rollouts.

        Args:
            actor: Feed-forward policy.
            critic: Feed-forward value function.
            storage: Storage of the simulator rollout.
            task: Task that computes the observations, rewards and terminations of imagined states.
            obs_groups: Observation groups of the actor, the critic and the dynamics.
            dynamics: Learned dynamics fitted to the simulator experience.
            imagination_storage: Storage of the imagined rollout. None disables imagination.
            max_imagined_episode_length: Number of steps after which an imagined episode restarts from replay.
            uncertainty_penalty_weight: Weight of the epistemic uncertainty added to the reward of each imagined step.
            use_real_rollouts: Whether the policy is also updated on the simulator rollouts.
            world_model_learning_rate: Learning rate of the world model.
            world_model_weight_decay: Weight decay of the world model.
            load_policy: Whether a checkpoint provides the policy and its training state by default. False trains the
                policy from scratch.
            load_world_model: Whether a checkpoint provides the world model by default. False fits the world model
                from scratch.
            **kwargs: Arguments of :class:`~rsl_rl.algorithms.ppo.PPO`.
        """
        if actor.is_recurrent or critic.is_recurrent:
            raise ValueError("MBPOPPO requires a feed-forward actor and critic.")
        if kwargs.get("rnd_cfg") is not None:
            raise ValueError("MBPOPPO does not support RND.")
        if kwargs.get("multi_gpu_cfg") is not None:
            raise ValueError("MBPOPPO does not support distributed training.")
        if imagination_storage is None and not use_real_rollouts:
            raise ValueError("MBPOPPO requires real or imagined rollouts to update the policy.")
        super().__init__(actor, critic, storage, **kwargs)

        self.task = task
        self.obs_groups = obs_groups
        self.dynamics = dynamics
        self.imagination_storage = imagination_storage
        self.max_imagined_episode_length = max_imagined_episode_length
        self.uncertainty_penalty_weight = uncertainty_penalty_weight
        self.use_real_rollouts = use_real_rollouts
        self.load_policy = load_policy
        self.load_world_model = load_world_model
        self._world_model_optimizer_cfg = {"lr": world_model_learning_rate, "weight_decay": world_model_weight_decay}
        self.world_model_optimizer = torch.optim.Adam(
            dynamics.world_model.parameters(), **self._world_model_optimizer_cfg
        )

        # Observation groups read by the actor and critic, shared by the real and imagined storage
        self._policy_obs_keys = list(dict.fromkeys(key for name in ("actor", "critic") for key in obs_groups[name]))
        self._final_obs_keys = list(
            dict.fromkeys(key for name in ("state", "labels", "prev_action") for key in obs_groups.get(name, ()))
        )

        # Initialize update counter and collection state
        self.num_updates = 0
        self._transition_start: TensorDict | None = None
        self._rollout: RecurrentRolloutState | None = None
        num_imagined_envs = imagination_storage.num_envs if imagination_storage is not None else 0
        self._imagined_episode_length = torch.zeros(num_imagined_envs, dtype=torch.long, device=self.device)
        self._imagined_episode_return = torch.zeros(num_imagined_envs, device=self.device)

    def act(self, obs: TensorDict) -> torch.Tensor:
        """Record the physical start of the transition and sample actions."""
        self._transition_start = TensorDict(
            {name: concatenate_observation_set(obs, self.obs_groups, name) for name in ("state", "goal", "context")},
            batch_size=obs.batch_size,
        )
        actions = super().act(obs.select(*self._policy_obs_keys))
        self._transition_start["actions"] = actions
        return actions

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict
    ) -> dict[str, torch.Tensor]:
        """Record the physical successor of the transition and the policy transition."""
        if self._transition_start is None:
            raise RuntimeError("act() must precede process_env_step().")
        step_dones = dones.reshape(-1).bool()
        self.dynamics.observe(
            self._transition_start,
            obs.select(*self.obs_groups["state"]),
            self._physical_successors(obs, step_dones, extras),
            step_dones,
        )
        self.dynamics.advance()
        self._transition_start = None
        if self._collects_real_rollouts:
            return super().process_env_step(obs, rewards, dones, extras)
        self.transition.clear()
        return {"Training/mean_reward": rewards}

    def compute_returns(self, obs: TensorDict) -> None:
        """Compute return and advantage targets of the real rollout."""
        if self._collects_real_rollouts:
            super().compute_returns(obs)

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        """Fit the dynamics, imagine rollouts and run the PPO update on the real and imagined rollouts.

        Returns:
            The mean losses and the statistics of the world model, the imagined rollouts and the policy update.
        """
        loss_dict, stats_dict = self._update_world_model()
        storages = [self.storage] if self._collects_real_rollouts else []
        if self._updates_policy and self.imagination_storage is not None and self.dynamics.ready:
            stats_dict.update(self._imagine())
            storages.append(self.imagination_storage)
        if storages:
            real_storage = self.storage
            self.storage = storages[0] if len(storages) == 1 else _JointRolloutStorage(storages)  # type: ignore
            try:
                policy_loss_dict, policy_stats_dict = super().update()
            finally:
                self.storage = real_storage
            loss_dict.update(policy_loss_dict)
            stats_dict.update(policy_stats_dict)
        self.num_updates += 1
        return loss_dict, stats_dict

    def train_mode(self) -> None:
        """Set train mode for learnable models."""
        super().train_mode()
        self.dynamics.world_model.train()

    def eval_mode(self) -> None:
        """Set evaluation mode for learnable models."""
        super().eval_mode()
        self.dynamics.world_model.eval()

    def save(self) -> dict:
        """Return a dict of all models for saving."""
        saved_dict = super().save()
        saved_dict["world_model_state_dict"] = self.dynamics.world_model.state_dict()
        saved_dict["world_model_optimizer_state_dict"] = self.world_model_optimizer.state_dict()
        return saved_dict

    def get_default_load_cfg(self) -> dict:
        """Return the default selection for resuming this algorithm's own checkpoints.

        The world model is included unless it was initialized from its own checkpoint or ``load_world_model`` is
        disabled, so that the policy can be resumed with a world model from another source or from scratch. The policy
        and its training state are included unless ``load_policy`` is disabled, so that a policy can be trained from
        scratch with the world model of a checkpoint.
        """
        load_cfg = super().get_default_load_cfg() if self.load_policy else {}
        load_world_model = self.load_world_model and self.dynamics.load_path is None
        return {**load_cfg, "world_model": load_world_model}

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Load specified models from a saved dict and discard the replay and imagined rollouts.

        The world-model optimizer keeps its configured learning rate and weight decay when its state is restored.
        """
        if load_cfg is None:
            load_cfg = self.get_default_load_cfg()
        if load_cfg.get("world_model"):
            if "world_model_state_dict" in loaded_dict:
                self.dynamics.world_model.load_state_dict(loaded_dict["world_model_state_dict"], strict=strict)
                if load_cfg.get("optimizer"):
                    self.world_model_optimizer.load_state_dict(loaded_dict["world_model_optimizer_state_dict"])
                    for group in self.world_model_optimizer.param_groups:
                        group.update(self._world_model_optimizer_cfg)
            else:
                warnings.warn("Checkpoint contains no world model; keeping the current one.", stacklevel=2)
        self.dynamics.clear()
        self._transition_start = None
        self._rollout = None
        return super().load(loaded_dict, load_cfg, strict)

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> MBPOPPO:
        """Construct the task, the learned dynamics and the PPO components."""
        # Resolve class callables and configs
        alg_class, alg_cfg = resolve_class(cfg["algorithm"])
        task_class, task_cfg = resolve_class(alg_cfg.pop("task_cfg"))
        world_model_cfg = alg_cfg.pop("world_model_cfg")
        num_imagined_envs = alg_cfg.pop("num_imagined_envs", 0)
        horizon = alg_cfg.pop("horizon", cfg["num_steps_per_env"])
        alg_cfg.pop("share_cnn_encoders", None)
        actor_class, actor_cfg = resolve_class(cfg["actor"])
        critic_class, critic_cfg = resolve_class(cfg["critic"])

        # Resolve symmetry config if used
        alg_cfg = resolve_symmetry_config(alg_cfg, env)

        # Resolve observation groups
        if "state" not in cfg["obs_groups"]:
            raise ValueError("MBPOPPO requires the 'state' observation set.")
        cfg["obs_groups"] = obs_groups = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])
        policy_obs_keys = list(dict.fromkeys(key for name in ("actor", "critic") for key in obs_groups[name]))
        example = obs.to(device)

        # Initialize the task and the learned dynamics
        task: DifferentiableTask = task_class(env=env, device=device, **task_cfg)
        state = concatenate_observation_set(example, obs_groups, "state")
        if concatenate_observation_set(example, obs_groups, "labels").shape[-1] != task.num_labels:
            raise ValueError("Label observation width must equal task.num_labels.")
        dynamics = RecurrentDynamics(task, obs_groups, state, env.num_actions, device=device, **world_model_cfg)

        # Check that the task synthesizes the observations of the actor and critic
        imagined = task.actor_obs(
            task.representation.unflatten(state),
            concatenate_observation_set(example, obs_groups, "goal"),
            concatenate_observation_set(example, obs_groups, "context"),
            state.new_zeros(env.num_envs, task.action_history_length, env.num_actions),
        )
        for key in policy_obs_keys:
            if key not in imagined or imagined[key].shape != example[key].shape:
                raise ValueError(f"Imagined observation '{key}' must match its environment observation shape.")

        # Initialize the actor and critic
        actor: MLPModel = actor_class(example, obs_groups, "actor", env.num_actions, **actor_cfg).to(device)
        print(f"Actor Model: {actor}")
        critic: MLPModel = critic_class(example, obs_groups, "critic", 1, **critic_cfg).to(device)
        print(f"Critic Model: {critic}")
        print(f"World Model: {dynamics.world_model}")

        # Initialize the storage of the real and imagined rollouts
        policy_obs = example.select(*policy_obs_keys)
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], policy_obs, [env.num_actions], device)
        imagination_storage = None
        if num_imagined_envs:
            imagined_obs = TensorDict(
                {key: value.new_zeros(num_imagined_envs, *value.shape[1:]) for key, value in policy_obs.items()},
                batch_size=[num_imagined_envs],
                device=device,
            )
            imagination_storage = RolloutStorage(
                "rl", num_imagined_envs, horizon, imagined_obs, [env.num_actions], device
            )

        # Initialize the algorithm
        alg: MBPOPPO = alg_class(
            actor,
            critic,
            storage,
            task,
            obs_groups,
            dynamics,
            imagination_storage,
            device=device,
            **alg_cfg,
            multi_gpu_cfg=cfg["multi_gpu"],
        )

        # Compile the algorithm's models if requested
        alg.compile(cfg.get("torch_compile_mode"))

        return alg

    @property
    def _updates_policy(self) -> bool:
        """Whether the dynamics have been fitted long enough in this run to update the policy."""
        return self.num_updates >= self.dynamics.num_warmup_iterations

    @property
    def _collects_real_rollouts(self) -> bool:
        """Whether the policy is updated on the simulator rollout of the current iteration."""
        return self.use_real_rollouts and self._updates_policy

    def _physical_successors(self, obs: TensorDict, dones: torch.Tensor, extras: dict) -> TensorDict:
        """Return the final observations of done environments and the returned observations of the others.

        Environments that capture ``final_obs`` on every step, signalled by ``extras["final_obs_every_step"]``, also
        provide successors from before interval events, which cut model-fitting windows through ``window_break``.
        """
        final_obs = extras.get("final_obs")
        every_step = extras.get("final_obs_every_step") is True
        if final_obs is None:
            if every_step or dones.any():
                raise ValueError("MBPOPPO requires extras['final_obs'] on every step containing a done.")
            final_obs = obs
        final = final_obs.select(*self._final_obs_keys).to(self.device)
        if every_step:
            return final
        returned = obs.select(*self._final_obs_keys).to(self.device)
        return TensorDict(
            {
                key: torch.where(dones.reshape(-1, *([1] * (value.ndim - 1))), value, returned[key])
                for key, value in final.items()
            },
            batch_size=final.batch_size,
        )

    def _update_world_model(self) -> tuple[dict[str, float], dict[str, float]]:
        """Fit the world model to replay and return its mean losses and evaluation statistics."""
        dynamics = self.dynamics
        if not dynamics.ready:
            return {}, {}
        batches = []
        for _ in range(dynamics.num_updates):
            loss, metrics = dynamics.compute_loss()
            self.world_model_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(dynamics.world_model.parameters(), self.max_grad_norm)
            self.world_model_optimizer.step()
            batches.append(metrics)
        loss_dict = {
            key.removesuffix("_loss"): torch.stack([metrics[key] for metrics in batches]).mean().item()
            for key in (batches[0] if batches else ())
        }
        stats_dict = {}
        if self.num_updates % dynamics.eval_interval == 0:
            stats_dict = {f"MBPO/{key}": value.item() for key, value in dynamics.evaluate().items()}
        return loss_dict, stats_dict

    @torch.inference_mode()
    def _imagine(self) -> dict[str, float]:
        """Collect an imagined rollout with the learned dynamics and compute its return targets."""
        storage = self.imagination_storage
        if self._rollout is None:
            # Randomize initial episode lengths so that the imagined episodes do not time out together
            self._rollout = self.dynamics.start_rollout(storage.num_envs)
            self._imagined_episode_length.random_(self.max_imagined_episode_length)
            self._imagined_episode_return.zero_()
        real_storage, self.storage = self.storage, storage
        mean_reward, mean_uncertainty, episode_lengths, episode_returns = 0.0, 0.0, [], []
        try:
            for _ in range(storage.num_transitions_per_env):
                actions = super().act(self._rollout.observations.select(*self._policy_obs_keys))
                self._rollout, rewards, termination_probs, uncertainty = self.dynamics.step(self._rollout, actions)
                rewards = rewards + self.uncertainty_penalty_weight * uncertainty
                self._imagined_episode_length += 1
                self._imagined_episode_return += rewards
                terminated = torch.bernoulli(termination_probs).bool()
                time_outs = (self._imagined_episode_length >= self.max_imagined_episode_length) & ~terminated
                dones = terminated | time_outs
                super().process_env_step(self._rollout.observations, rewards, dones, {"time_outs": time_outs})
                mean_reward += rewards.mean().item()
                mean_uncertainty += uncertainty.mean().item()
                done_ids = dones.nonzero().squeeze(-1)
                if len(done_ids):
                    episode_lengths.append(self._imagined_episode_length[done_ids].float())
                    episode_returns.append(self._imagined_episode_return[done_ids])
                    self._imagined_episode_length[done_ids] = 0
                    self._imagined_episode_return[done_ids] = 0.0
                    self._rollout = self.dynamics.reset_rollout(self._rollout, done_ids)
            super().compute_returns(self._rollout.observations.select(*self._policy_obs_keys))
        finally:
            self.storage = real_storage
        stats_dict = {
            "MBPO/imagined_reward": mean_reward / storage.num_transitions_per_env,
            "MBPO/epistemic_uncertainty": mean_uncertainty / storage.num_transitions_per_env,
        }
        if episode_lengths:
            stats_dict["MBPO/imagined_episode_length"] = torch.cat(episode_lengths).mean().item()
            stats_dict["MBPO/imagined_episode_return"] = torch.cat(episode_returns).mean().item()
        return stats_dict


class _JointRolloutStorage:
    """View of several rollout storages as one for the PPO update."""

    def __init__(self, storages: list[RolloutStorage]) -> None:
        """Bind the storages whose mini-batches are concatenated."""
        self.storages = storages

    @property
    def observations(self) -> TensorDict:
        """Return the observations of all storages with shape (num_transitions, 1)."""
        return torch.cat([storage.observations.flatten(0, 1) for storage in self.storages]).unsqueeze(1)

    def mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator[RolloutStorage.Batch, None, None]:
        """Yield mini-batches that hold the same share of every storage."""
        generators = [storage.mini_batch_generator(num_mini_batches, num_epochs) for storage in self.storages]
        for batches in zip(*generators):
            yield RolloutStorage.Batch(
                observations=torch.cat([batch.observations for batch in batches]),
                actions=torch.cat([batch.actions for batch in batches]),
                values=torch.cat([batch.values for batch in batches]),
                advantages=torch.cat([batch.advantages for batch in batches]),
                returns=torch.cat([batch.returns for batch in batches]),
                old_actions_log_prob=torch.cat([batch.old_actions_log_prob for batch in batches]),
                old_distribution_params=tuple(
                    torch.cat(params) for params in zip(*(batch.old_distribution_params for batch in batches))
                ),
            )

    def clear(self) -> None:
        """Reset the write cursor of every storage."""
        for storage in self.storages:
            storage.clear()
