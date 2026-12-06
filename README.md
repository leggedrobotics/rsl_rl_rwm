# Model-Based RSL-RL

This is a fork of the `extras` branch of [RSL-RL](https://github.com/leggedrobotics/rsl_rl) that adds model-based
reinforcement learning for [Robotic World Model](https://sites.google.com/view/roboticworldmodel) and
[Uncertainty-Aware Robotic World Model](https://sites.google.com/view/uncertainty-aware-rwm). The Isaac Lab tasks that
use it are in [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model).

<table>
  <tr>
    <th width="48%">Robotic World Model (RWM)</th>
    <th width="52%">Uncertainty-Aware Robotic World Model (RWM-U)</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="docs/rwm.jpg" alt="Imagined rollouts of RWM, the simulated ground truth and the hardware deployment over time">
    </td>
    <td align="center" valign="top">
      <img src="docs/rwm_u.jpg" alt="Hardware deployment of policies learned offline with RWM-U for different uncertainty penalties">
    </td>
  </tr>
  <tr>
    <td valign="top">
      <b>Paper:</b> <a href="https://arxiv.org/abs/2501.10100">Robotic World Model: A Neural Network Simulator for
      Robust Policy Optimization in Robotics</a><br>
      <b>Project page:</b>
      <a href="https://sites.google.com/view/roboticworldmodel">sites.google.com/view/roboticworldmodel</a>
    </td>
    <td valign="top">
      <b>Paper:</b> <a href="https://arxiv.org/abs/2504.16680">Uncertainty-Aware Robotic World Model Makes Offline
      Model-Based Reinforcement Learning Work on Real Robots</a><br>
      <b>Project page:</b>
      <a href="https://sites.google.com/view/uncertainty-aware-rwm">sites.google.com/view/uncertainty-aware-rwm</a>
    </td>
  </tr>
</table>

**Authors:** [Chenhao Li](https://breadli428.github.io/), [Andreas Krause](https://las.inf.ethz.ch/krausea),
[Marco Hutter](https://rsl.ethz.ch/the-lab/people/person-detail.MTIxOTEx.TGlzdC8yNDQxLC0xNDI1MTk1NzM1.html)<br>
**Affiliation:** [ETH AI Center](https://ai.ethz.ch/), [Learning & Adaptive Systems Group](https://las.inf.ethz.ch/)
and [Robotic Systems Lab](https://rsl.ethz.ch/), [ETH Zurich](https://ethz.ch/en.html)

## News

- **2026-12-07:** Released rwm-v2.0 on the `extras` branch of RSL-RL 6. The version based on RSL-RL 3.1 is tagged
  rwm-v1.0 and kept on the `legacy` branch.
- **2025-11-24:** Initial release.

## RSL-RL

**RSL-RL** is a GPU-accelerated, lightweight learning library for robotics research. Its compact design allows
researchers to prototype and test new ideas without the overhead of modifying large, complex libraries. RSL-RL supports
multi-GPU training and features common algorithms for robot learning.

This fork builds on the `extras` branch of RSL-RL, which holds additional features that are not part of the core
library, see the [Extras Documentation](https://leggedrobotics.github.io/rsl_rl/extras/). On top of it, the fork adds
model-based policy optimization:

- **MBPO-PPO** (`rsl_rl/algorithms/mbpo_ppo.py`): PPO on rollouts imagined by a learned world model, together with
  the rollouts of the environment. With an ensemble world model, the imagined rewards can be penalized with its
  epistemic uncertainty (`uncertainty_penalty_weight`), which makes offline policy optimization from a fixed dataset
  possible.
- **Recurrent world model** (`rsl_rl/extensions/recurrent_dynamics.py`): a recurrent network, optionally an
  ensemble, that predicts the next state, contacts and terminations autoregressively, with the replay buffer and the
  imagination rollouts that MBPO-PPO uses.

## Key Features

- **Minimal, readable codebase** with clear extension points for rapid prototyping.
- **Robotics-first methods** including PPO, SAC, Student-Teacher Distillation and model-based MBPO-PPO.
- **High-throughput training** with native Multi-GPU support.
- **Proven performance** in numerous research publications.

## Learning Environments

The model-based algorithms of this fork are used by
[robotic_world_model](https://github.com/leggedrobotics/robotic_world_model), the Isaac Lab tasks of RWM and RWM-U.

## Installation

Before installing, ensure that Python `3.9+` is available. It is recommended to install the library in a virtual
environment (e.g. using `venv` or `conda`), which is often already created by the used environment library (e.g.
Isaac Lab). If so, make sure to activate it before installing this fork.

### Installing as a dependency

```bash
pip install git+https://github.com/leggedrobotics/rsl_rl_rwm.git
```

### Installing for development

```bash
git clone https://github.com/leggedrobotics/rsl_rl_rwm.git
cd rsl_rl_rwm
pip install -e .
```

## Citation

If you use the model-based reinforcement learning of this fork, please cite:

```text
@article{li2025robotic,
  title={Robotic World Model: A Neural Network Simulator for Robust Policy Optimization in Robotics},
  author={Li, Chenhao and Krause, Andreas and Hutter, Marco},
  journal={arXiv preprint arXiv:2501.10100},
  year={2025}
}
@article{li2025uncertainty,
  title={Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on Real Robots},
  author={Li, Chenhao and Krause, Andreas and Hutter, Marco},
  journal={arXiv preprint arXiv:2504.16680},
  year={2025}
}
```
