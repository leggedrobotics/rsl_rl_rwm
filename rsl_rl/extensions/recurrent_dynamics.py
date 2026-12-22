# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fit recurrent ensemble dynamics from replay and use them for imagined rollouts."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from torch import nn
from typing import NamedTuple

from rsl_rl.env.differentiable_task import DifferentiableTask, State, concatenate_observation_set
from rsl_rl.modules import MLP, HiddenState
from rsl_rl.storage import ReplayBuffer
from rsl_rl.utils import resolve_class


class RecurrentRolloutState(NamedTuple):
    """Physical state, task features and model memory at one step of an imagined rollout."""

    state: State
    goal: torch.Tensor
    context: torch.Tensor
    action_history: torch.Tensor
    hidden_state: HiddenState
    model_ids: torch.Tensor
    observations: TensorDict


class RecurrentDynamics:
    """Learn history-conditioned transitions from simulator experience and generate imagined trajectories.

    The world model is conditioned on up to ``history_length`` real transitions and trained to forecast up to
    ``window_length`` steps autoregressively. Histories start at episode resets and forecasts stop at episode ends
    and external state edits, so every replayed transition is fitted equally often. With a ``label_lookahead`` above
    one, the task's ``label_targets`` forms the label targets of a step from its labels and those of the following
    steps, e.g. to predict a termination before it happens. Imagined rollouts start from replayed histories, follow
    one ensemble member per rollout and report the disagreement between the members as epistemic uncertainty. A
    recorded dataset, which the task loads with ``load_dataset``, can be combined with the experience of the run. It
    is placed in the replay before the first step, e.g. to keep events in replay that the run itself rarely shows.

    References:
        - Li et al. "Robotic World Model: A Neural Network Simulator for Robust Policy Optimization in Robotics."
          arXiv preprint arXiv:2501.10100 (2025).
        - Li et al. "Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on
          Real Robots." arXiv preprint arXiv:2504.16680 (2025).
    """

    def __init__(
        self,
        task: DifferentiableTask,
        obs_groups: dict[str, list[str]],
        state: torch.Tensor,
        num_actions: int,
        model: dict,
        history_length: int = 32,
        window_length: int = 8,
        label_lookahead: int = 1,
        num_warmup_iterations: int = 0,
        num_updates: int = 20,
        batch_size: int = 5000,
        loss_weights: dict[str, float] | None = None,
        state_bound_margin: float | None = 0.5,
        replay_buffer_capacity: int = 1_000_000,
        max_replay_memory_fraction: float | None = None,
        num_eval_trajectories: int = 100,
        eval_trajectory_length: int = 400,
        eval_interval: int = 50,
        load_path: str | None = None,
        dataset_path: str | None = None,
        device: str = "cpu",
    ) -> None:
        """Build the predictor from a sample state and allocate replay on the first real step.

        Args:
            task: Task that computes the observations, rewards and terminations of imagined states.
            obs_groups: Observation groups of the state, the goal, the context and the labels.
            state: Sample of the flat physical state. Shape: (num_envs, state_dim).
            num_actions: Number of action dimensions.
            model: Configuration of the world model, see :class:`RecurrentWorldModel`.
            history_length: Number of steps that condition a prediction.
            window_length: Number of steps that are forecast autoregressively for the loss.
            label_lookahead: Number of steps, starting at the predicted one, whose labels form the label targets of a
                step. Above one, the task implements ``label_targets``.
            num_warmup_iterations: Learner iterations of a run that fit only the dynamics.
            num_updates: Optimizer steps per learner iteration. Zero keeps the dynamics fixed.
            batch_size: Replay windows per ensemble member and optimizer step.
            loss_weights: Weights of the ``state``, ``bound`` and ``label`` losses. Missing weights are one.
            state_bound_margin: Fraction of the range of the replayed states by which an imagined state may leave
                that range before its rollout terminates. None never terminates a rollout for leaving the range.
            replay_buffer_capacity: Replay capacity in transitions across all environments.
            max_replay_memory_fraction: Fraction of the free CUDA memory available to replay. None does not limit it.
            num_eval_trajectories: Replayed action sequences along which long forecasts are evaluated.
            eval_trajectory_length: Number of steps of the evaluated forecasts.
            eval_interval: Learner iterations between forecast evaluations.
            load_path: Checkpoint from which the world model is initialized.
            dataset_path: Recorded dataset that is combined with the experience of the run in replay. The task
                implements ``load_dataset``, which returns its transitions in recorded order. Replay holds them
                in one equally long segment per environment and overwrites them first when it is full.
            device: Device of the world model and replay.
        """
        if history_length < 1 or window_length < 1 or label_lookahead < 1:
            raise ValueError("history_length, window_length and label_lookahead must be positive.")
        self.task = task
        self.obs_groups = obs_groups
        self.num_actions = num_actions
        self.history_length = history_length
        self.window_length = window_length
        self.label_lookahead = label_lookahead
        self.num_warmup_iterations = num_warmup_iterations
        self.num_updates = num_updates
        self.batch_size = batch_size
        self.loss_weights = {"state": 1.0, "bound": 1.0, "label": 1.0, **(loss_weights or {})}
        self.state_bound_margin = state_bound_margin
        self.num_eval_trajectories = num_eval_trajectories
        self.eval_trajectory_length = eval_trajectory_length
        self.eval_interval = eval_interval
        self.load_path = load_path
        self.device = device
        model_class, model_cfg = resolve_class(model)
        self.world_model: RecurrentWorldModel = model_class(
            state.shape[-1], num_actions, num_labels=task.num_labels, **model_cfg
        ).to(device)
        if load_path is not None:
            loaded_dict = torch.load(load_path, weights_only=False, map_location=device)
            self.world_model.load_state_dict(loaded_dict["world_model_state_dict"])
        self.storage = ReplayBuffer(
            state.shape[0],
            replay_buffer_capacity,
            min_steps_per_env=history_length + window_length,
            max_memory_fraction=max_replay_memory_fraction,
            device=device,
        )
        self._state_bounds: tuple[torch.Tensor, torch.Tensor] | None = None
        self._dataset: TensorDict | None = None
        if dataset_path is not None:
            dataset = task.load_dataset(dataset_path).to(device)
            num_steps = len(dataset) // state.shape[0]
            if num_steps == 0:
                raise ValueError("The dataset must hold at least one transition per environment.")
            self._dataset = dataset[: num_steps * state.shape[0]].reshape(state.shape[0], num_steps)
            self._dataset["window_break"] = torch.zeros_like(self._dataset["dones"])
            self._dataset["dones"][:, -1] = True
            self._add_dataset()

    @property
    def ready(self) -> bool:
        """Return whether replay holds real steps for a learner update and for rollout starts."""
        return self.storage.num_steps > 0

    def observe(self, transition: TensorDict, obs: TensorDict, final: TensorDict, done: torch.Tensor) -> None:
        """Store the physical successor of a real transition.

        The applied action is read from the successor's ``prev_action`` observation set when the environment reports
        it, e.g. when it replays a dataset, and from the transition otherwise. A successor that differs from the
        following observation without an episode end marks an external state edit, at which forecasts stop. Only
        environments that capture the successors before such edits on every step show them.

        Args:
            transition: State, goal, context and actions at the start of the transition.
            obs: Observations after the step, which follow the reset where an episode ended.
            final: Observations of the successor before any reset.
            done: Whether the episode ended with the transition. Shape: (num_envs,).
        """
        groups = self.obs_groups
        successor = concatenate_observation_set(final, groups, "state")
        window_break = (concatenate_observation_set(obs, groups, "state") != successor).any(dim=-1) & ~done
        stored = transition.clone(recurse=False)
        if "prev_action" in groups:
            stored["actions"] = concatenate_observation_set(final, groups, "prev_action")
        stored.update({
            "next_state": successor,
            "labels": concatenate_observation_set(final, groups, "labels"),
            "dones": done,
            "window_break": window_break,
        })
        self.storage.write_transition(stored)

    def advance(self) -> None:
        """Count the collected step after its replay write."""
        self.storage.advance()
        self._state_bounds = None

    def clear(self) -> None:
        """Discard the experience in replay after loading a checkpoint. The dataset stays."""
        self.storage.clear()
        self._state_bounds = None
        self._add_dataset()

    def start_rollout(self, batch_size: int) -> RecurrentRolloutState:
        """Start imagined rollouts at replayed states with model memory warmed up on their real history.

        Any replayed state can start a rollout. States early in an episode start with the shorter history since the
        reset.
        """
        model = self.world_model
        window, valid = self.storage.sample_sequence(
            batch_size, ("state", "actions", "goal", "context"), history_length=self.history_length - 1
        )
        valid = valid[:, :-1]
        hidden_state = model.encode_history(
            model.normalize_state(window["state"][:, :-1]), model.normalize_actions(window["actions"][:, :-1]), valid
        )
        state = self.task.representation.unflatten(window["state"][:, -1])
        goal, context = window["goal"][:, -1], window["context"][:, -1]
        length = self.task.action_history_length
        action_history = window["actions"].new_zeros(batch_size, length, self.num_actions)
        previous = (window["actions"][:, :-1] * valid[..., None])[:, -length:]
        if previous.shape[1]:
            action_history[:, -previous.shape[1] :] = previous
        model_ids = torch.randint(model.ensemble_size, (batch_size,), device=self.device)
        observations = self._actor_obs(state, goal, context, action_history)
        return RecurrentRolloutState(state, goal, context, action_history, hidden_state, model_ids, observations)

    def reset_rollout(self, rollout: RecurrentRolloutState, ids: torch.Tensor) -> RecurrentRolloutState:
        """Restart the selected rollouts from replay in place."""
        fresh = self.start_rollout(len(ids))
        for name in ("goal", "context", "action_history", "model_ids", "observations"):
            getattr(rollout, name)[ids] = getattr(fresh, name)
        for old, new in zip(rollout.state, fresh.state):
            old[ids] = new
        for old, new in zip(_hidden_tensors(rollout.hidden_state), _hidden_tensors(fresh.hidden_state)):
            old[:, ids] = new
        return rollout

    def step(
        self, rollout: RecurrentRolloutState, actions: torch.Tensor
    ) -> tuple[RecurrentRolloutState, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict a successor and return the next rollout state, reward, termination and epistemic uncertainty.

        A rollout also terminates when its predicted state leaves the range of the replayed states, beyond which the
        world model has no support.

        Args:
            rollout: Rollout state before the step.
            actions: Actions of the policy. Shape: (batch_size, num_actions).

        Returns:
            The rollout state after the step, and the reward, the termination probability and the epistemic
            uncertainty of the step, each with shape (batch_size,).
        """
        model, task = self.world_model, self.task
        state, goal, context, action_history, hidden_state, model_ids, _ = rollout
        means, _, logits, hidden_state = model(
            model.normalize_state(task.representation.features(state)).unsqueeze(1),
            model.normalize_actions(actions).unsqueeze(1),
            hidden_state,
        )
        index = model_ids.view(1, -1, 1)
        prediction = means.gather(0, index.expand(1, -1, means.shape[-1])).squeeze(0)
        labels = None
        if logits is not None:
            labels = task.label_activation(logits.gather(0, index.expand(1, -1, logits.shape[-1])).squeeze(0))
        prediction = model.denormalize_state(prediction)
        raw_next = task.representation.unflatten(prediction)
        next_state = task.post_dynamics(state, raw_next, labels, actions, context)
        reward = task.reward(state, actions, next_state, goal, action_history, labels=labels)
        terminal = task.termination_prob(next_state, goal, labels=labels)
        if self.state_bound_margin is not None:
            low, high = self._get_state_bounds()
            terminal = torch.where(((prediction < low) | (prediction > high)).any(dim=-1), 1.0, terminal)
        goal, context = task.advance(next_state, goal, context)
        action_history = torch.cat((action_history[:, 1:], actions[:, None]), dim=1)
        observations = self._actor_obs(next_state, goal, context, action_history)
        uncertainty = means.std(dim=0).sum(dim=-1) if model.ensemble_size > 1 else torch.zeros_like(reward)
        rollout = RecurrentRolloutState(
            next_state, goal, context, action_history, hidden_state, model_ids, observations
        )
        return rollout, reward, terminal, uncertainty

    def compute_loss(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute state and label losses over autoregressive forecasts from replay.

        Every ensemble member is fitted to its own windows. Forecasts start at any replayed transition, feed sampled
        predictions back into the model and are masked after an episode end or an external state edit. The successor
        labels are predicted along the same forecasts. With a label look-ahead, the task forms their targets from the
        labels of each step and of the steps that follow it.

        Returns:
            The weighted sum of the losses and the detached value of each loss.
        """
        model = self.world_model
        history, forecast, lookahead = self.history_length - 1, self.window_length, self.label_lookahead
        window, valid = self.storage.sample_sequence(
            model.ensemble_size * self.batch_size,
            ("state", "actions", "next_state", "labels"),
            forecast + lookahead - 1,
            history,
        )
        states = model.normalize_state(window["state"][:, : history + forecast])
        actions = model.normalize_actions(window["actions"][:, : history + forecast])
        targets = model.normalize_state(window["next_state"][:, : history + forecast])
        labels = window["labels"].float() * valid[..., None]
        hidden_state = model.encode_history(states[:, :history], actions[:, :history], valid[:, :history])
        mask = valid[:, history : history + forecast].float()
        mask = mask / mask.sum()
        state, errors, label_errors = states[:, history], [], []
        for step in range(history, history + forecast):
            mean, std, logits, hidden_state = model(
                state[:, None], actions[:, step : step + 1], hidden_state, per_member=True
            )
            state = (mean + std * torch.randn_like(mean)).flatten(0, 1)
            errors.append((state - targets[:, step]).square().sum(dim=-1))
            if logits is not None:
                label_targets = labels[:, step]
                if lookahead > 1:
                    label_targets = self.task.label_targets(labels[:, step : step + lookahead])
                label_errors.append(self.task.label_loss(logits.flatten(0, 1), label_targets))
        metrics = {
            "world_model_state_loss": (torch.stack(errors, dim=1) * mask).sum(),
            "world_model_bound_loss": model.log_delta_logstd.exp().mean(),
        }
        loss = (
            self.loss_weights["state"] * metrics["world_model_state_loss"]
            + self.loss_weights["bound"] * metrics["world_model_bound_loss"]
        )
        if label_errors:
            metrics["world_model_label_loss"] = (torch.stack(label_errors, dim=1) * mask).sum()
            loss = loss + self.loss_weights["label"] * metrics["world_model_label_loss"]
        return loss, {key: value.detach() for key, value in metrics.items()}

    @torch.no_grad()
    def evaluate(self) -> dict[str, torch.Tensor]:
        """Return the relative error of long autoregressive forecasts along replayed action sequences."""
        model = self.world_model
        history, length = self.history_length, self.history_length - 1 + self.eval_trajectory_length
        if self.storage.num_steps < length:
            return {}
        counts = self.storage.compute_complete_window_counts(length)
        if counts[-1] == 0:
            return {}
        window, _ = self.storage.sample_sequence(
            self.num_eval_trajectories, ("state", "actions", "next_state"), length, complete_window_counts=counts
        )
        states = model.normalize_state(window["state"])
        actions = model.normalize_actions(window["actions"])
        targets = model.normalize_state(window["next_state"][:, history - 1 :])
        hidden_state = model.encode_history(states[:, : history - 1], actions[:, : history - 1])
        state, predictions = states[:, history - 1], []
        for step in range(self.eval_trajectory_length):
            means, _, _, hidden_state = model(state[:, None], actions[:, history - 1 + step, None], hidden_state)
            state = means.mean(dim=0)
            predictions.append(state)
        error = (torch.stack(predictions, dim=1) - targets).abs().sum() / targets.abs().sum()
        return {"autoregressive_error": error}

    def _actor_obs(
        self, state: State, goal: torch.Tensor, context: torch.Tensor, action_history: torch.Tensor
    ) -> TensorDict:
        """Build the noisy policy inputs of an imagined state."""
        observations = self.task.actor_obs(state, goal, context, action_history)
        observations["policy"] = self.task.add_noise(observations["policy"])
        return observations

    def _add_dataset(self) -> None:
        """Write the segments of the dataset into replay, ahead of the experience of the run."""
        if self._dataset is not None:
            for step in range(self._dataset.shape[1]):
                self.storage.add_transition(self._dataset[:, step])

    def _get_state_bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the range of the replayed successor states, widened by the margin on both sides."""
        if self._state_bounds is None:
            states = self.storage.transitions["next_state"][: self.storage.num_steps].flatten(0, 1)
            low, high = states.amin(dim=0), states.amax(dim=0)
            margin = self.state_bound_margin * (high - low)
            self._state_bounds = (low - margin, high + margin)
        return self._state_bounds


class RecurrentWorldModel(nn.Module):
    """Predict the next physical state and optional event labels from a state-action history.

    A recurrent network summarizes the history. An ensemble of heads predicts the mean and standard deviation of
    the normalized successor, as a residual on the last state, and a second ensemble of heads on the same network
    predicts successor event labels. States and actions are normalized with fixed statistics.
    """

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        num_labels: int = 0,
        ensemble_size: int = 1,
        rnn_type: str = "gru",
        rnn_hidden_dim: int = 256,
        rnn_num_layers: int = 2,
        hidden_dims: tuple[int, ...] | list[int] = (128,),
        label_hidden_dims: tuple[int, ...] | list[int] = (128,),
        activation: str = "relu",
        state_mean: list[float] | None = None,
        state_std: list[float] | None = None,
        action_mean: list[float] | None = None,
        action_std: list[float] | None = None,
    ) -> None:
        """Build the recurrent networks, the ensemble heads and the fixed normalization statistics.

        Args:
            state_dim: Number of state dimensions.
            num_actions: Number of action dimensions.
            num_labels: Number of event labels predicted with the successor. Zero predicts none.
            ensemble_size: Number of ensemble members.
            rnn_type: Type of the recurrent network, ``"gru"`` or ``"lstm"``.
            rnn_hidden_dim: Hidden dimension of the recurrent network.
            rnn_num_layers: Number of layers of the recurrent network.
            hidden_dims: Hidden dimensions of the state heads.
            label_hidden_dims: Hidden dimensions of the label heads.
            activation: Activation function of the heads.
            state_mean: Mean of each state dimension used to normalize the states. None uses zero.
            state_std: Standard deviation of each state dimension used to normalize the states. None uses one.
            action_mean: Mean of each action dimension used to normalize the actions. None uses zero.
            action_std: Standard deviation of each action dimension used to normalize the actions. None uses one.
        """
        super().__init__()
        self.ensemble_size = ensemble_size
        rnn_class = nn.GRU if rnn_type.lower() == "gru" else nn.LSTM
        input_dim = state_dim + num_actions
        self.rnn = rnn_class(input_dim, rnn_hidden_dim, rnn_num_layers, batch_first=True)
        self.mean_heads = nn.ModuleList(
            MLP(rnn_hidden_dim, state_dim, hidden_dims, activation) for _ in range(ensemble_size)
        )
        self.logstd_heads = nn.ModuleList(
            MLP(rnn_hidden_dim, state_dim, hidden_dims, activation) for _ in range(ensemble_size)
        )
        self.min_logstd = nn.Parameter(torch.full((ensemble_size, 1, state_dim), -5.0))
        self.log_delta_logstd = nn.Parameter(torch.zeros(ensemble_size, 1, state_dim))
        self.label_heads = None
        if num_labels:
            self.label_heads = nn.ModuleList(
                MLP(rnn_hidden_dim, num_labels, label_hidden_dims, activation) for _ in range(ensemble_size)
            )
        for name, values, size, default in (
            ("state_mean", state_mean, state_dim, 0.0),
            ("state_std", state_std, state_dim, 1.0),
            ("action_mean", action_mean, num_actions, 0.0),
            ("action_std", action_std, num_actions, 1.0),
        ):
            buffer = torch.full((size,), default) if values is None else torch.tensor(values, dtype=torch.float)
            if buffer.shape != (size,):
                raise ValueError(f"{name} must contain one value per dimension.")
            self.register_buffer(name, buffer)

    def forward(
        self, state: torch.Tensor, actions: torch.Tensor, hidden_state: HiddenState = None, per_member: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, HiddenState]:
        """Predict the normalized successor and its event labels for the last step of a state-action sequence.

        Args:
            state: Normalized states. Shape: (batch_size, length, state_dim).
            actions: Normalized actions applied at the states. Shape: (batch_size, length, num_actions).
            hidden_state: Memory of the preceding history.
            per_member: Whether the batch holds one equally sized block of rows per ensemble member, each predicted
                by its own head. Otherwise every head predicts all rows.

        Returns:
            Mean and standard deviation of the successor for each member with shape
            (ensemble_size, batch_size, state_dim), the label logits for each member with shape
            (ensemble_size, batch_size, num_labels) or None without labels, and the updated memory.
        """
        features, hidden_state = self.rnn(torch.cat((state, actions), dim=-1), hidden_state)
        features = self._split_members(features[:, -1], per_member)
        mean = torch.stack([head(x) for head, x in zip(self.mean_heads, features)])
        mean = mean + self._split_members(state[:, -1], per_member)
        logstd = torch.stack([head(x) for head, x in zip(self.logstd_heads, features)])
        max_logstd = self.min_logstd + self.log_delta_logstd.exp()
        logstd = max_logstd - nn.functional.softplus(max_logstd - logstd)
        logstd = self.min_logstd + nn.functional.softplus(logstd - self.min_logstd)
        logits = None
        if self.label_heads is not None:
            logits = torch.stack([head(x) for head, x in zip(self.label_heads, features)])
        return mean, logstd.exp(), logits, hidden_state

    def encode_history(
        self, state: torch.Tensor, actions: torch.Tensor, valid: torch.Tensor | None = None
    ) -> HiddenState:
        """Return the memory of the recurrent network after a normalized state-action history.

        Args:
            state: Normalized states. Shape: (batch_size, length, state_dim).
            actions: Normalized actions applied at the states. Shape: (batch_size, length, num_actions).
            valid: Steps that belong to the history of each row, which are its last ones. Rows with a shorter history
                are padded in front. Shape: (batch_size, length).
        """
        hidden_state = state.new_zeros(self.rnn.num_layers, state.shape[0], self.rnn.hidden_size)
        hidden_state = (hidden_state, hidden_state.clone()) if isinstance(self.rnn, nn.LSTM) else hidden_state
        if not state.shape[1]:
            return hidden_state
        inputs = torch.cat((state, actions), dim=-1)
        if valid is None:
            return self.rnn(inputs, hidden_state)[1]
        length = valid.shape[1]
        lengths = valid.sum(dim=1)
        steps = (torch.arange(length, device=valid.device) + length - lengths[:, None]).clamp(max=length - 1)
        inputs = nn.utils.rnn.pack_padded_sequence(
            inputs.gather(1, steps[..., None].expand_as(inputs)),
            lengths.clamp(min=1).cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        hidden_state = self.rnn(inputs, hidden_state)[1]
        nonempty = (lengths > 0)[None, :, None]
        if isinstance(hidden_state, tuple):
            return tuple(memory * nonempty for memory in hidden_state)
        return hidden_state * nonempty

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        """Normalize physical states."""
        return (state - self.state_mean) / self.state_std

    def denormalize_state(self, state: torch.Tensor) -> torch.Tensor:
        """Recover physical states from normalized ones."""
        return state * self.state_std + self.state_mean

    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Normalize actions."""
        return (actions - self.action_mean) / self.action_std

    def _split_members(self, x: torch.Tensor, per_member: bool) -> torch.Tensor:
        """Return one block of rows per ensemble member."""
        return x.unflatten(0, (self.ensemble_size, -1)) if per_member else x.expand(self.ensemble_size, *x.shape)


def _hidden_tensors(hidden_state: HiddenState) -> tuple[torch.Tensor, ...]:
    """Return the memory tensors of the recurrent network, each with shape (num_layers, batch_size, hidden_dim)."""
    return hidden_state if isinstance(hidden_state, tuple) else (hidden_state,)
