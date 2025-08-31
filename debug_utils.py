from __future__ import annotations
import argparse
import math
from dataclasses import dataclass
from typing import Tuple, Sequence, Union
import sys
from config_io import load_spec

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal, Independent, Bernoulli

from dataclasses import asdict

import json

import inspect
from pprint import pprint

def dump_env_params(env):
    base = env.unwrapped
    sig = inspect.signature(base.__init__)
    keys = [k for k in sig.parameters.keys() if k != "self"]

    params = {k: getattr(base, k) for k in keys if hasattr(base, k)}

    # wrapper info (e.g., TimeLimit’s _max_episode_steps)
    wrappers = []
    e = env
    while hasattr(e, "env"):  # walk wrapper stack
        if hasattr(e, "_max_episode_steps"):
            wrappers.append(
                {"wrapper": e.__class__.__name__, "max_episode_steps": e._max_episode_steps}
            )
        else:
            wrappers.append({"wrapper": e.__class__.__name__})
        e = e.env

    info = {
        "spec_id": getattr(env, "spec", None).id if getattr(env, "spec", None) else None,
        "spec_kwargs": getattr(env, "spec", None).kwargs if getattr(env, "spec", None) else None,
        "observation_space": env.observation_space,
        "action_space": env.action_space,
        "render_fps": getattr(base, "metadata", {}).get("render_fps", None)
                      if isinstance(getattr(base, "metadata", {}), dict) else None,
        "params": params,
        "wrappers": wrappers,
    }
    pprint(info)

def _n_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

def dump_ppo_params(
    cfg,                          # PPOConfig dataclass
    env: Optional[gym.Env] = None,
    pi:  Optional[torch.nn.Module] = None,
    vf:  Optional[torch.nn.Module] = None,
    out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Return (and optionally print/save) a dict with PPO/training parameters.
    - Always includes all fields from PPOConfig.
    - Adds derived info if env/pi/vf are provided.
    """
    d: Dict[str, Any] = asdict(cfg)

    # Derived from env (if given)
    if env is not None:
        obs_shape = getattr(env.observation_space, "shape", None)
        act_space = getattr(env, "action_space", None)
        if obs_shape is not None:
            d.setdefault("_derived", {})["obs_dim"] = int(np.prod(obs_shape))
        if act_space is not None:
            if isinstance(act_space, gym.spaces.Discrete):
                d.setdefault("_derived", {}).update(
                    action_type="Discrete",
                    act_dim=act_space.n,
                )
            elif isinstance(act_space, gym.spaces.Box):
                d.setdefault("_derived", {}).update(
                    action_type="Continuous",
                    act_dim=int(np.prod(act_space.shape)),
                    act_low=np.array(act_space.low, dtype=float).tolist(),
                    act_high=np.array(act_space.high, dtype=float).tolist(),
                )

    # Policy details (if given)
    if pi is not None:
        eps = getattr(pi, "epsilon", None)
        eps_val = float(eps.item()) if (eps is not None and hasattr(eps, "item")) else (
            float(eps) if eps is not None else None
        )
        std = getattr(pi, "std", None)
        if std is not None:
            try:
                std_val = np.asarray(std.detach().cpu()).astype(float).tolist()
            except Exception:
                std_val = float(std)
        else:
            std_val = None

        d["_policy"] = {
            "class": pi.__class__.__name__,
            "trainable_params": _n_params(pi),
            "epsilon": eps_val,
            "std": std_val,
        }

    # Value function details (if given)
    if vf is not None:
        d["_value_fn"] = {
            "class": vf.__class__.__name__,
            "trainable_params": _n_params(vf),
        }

    # Pretty print
    txt = json.dumps(d, indent=2)
    print(txt)
    if out_path:
        with open(out_path, "w") as f:
            f.write(txt)
    return d