# config_io.py
from __future__ import annotations
import numpy as np

try:
    import tomllib  # py>=3.11
except ModuleNotFoundError:        # py<=3.10: pip install tomli
    import tomli as tomllib

def load_spec(path: str) -> dict:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)

    base = cfg["env"]["base"]
    tokens = cfg["env"].get("tokens", {})
    train = cfg["train"]

    # Map spec -> env kwargs (your class uses force_mag, x_threshold, theta_threshold_radians)
    env_kwargs = dict(
        mu_c=float(base["mu_c"]),
        mu_p=float(base["mu_p"]),
        force_mag=float(base["max_N"]),
        x_threshold=float(base["x_th"]),
        theta_threshold_radians=float(np.deg2rad(base["theta_th_deg"])),  # convert degrees -> radians
    )

    token_kwargs = dict(
        token_dist_coef=float(tokens.get("token_dist_coef", 0.6)),
        token_collected_coef=float(tokens.get("token_collected_coef", 100.0)),
    )

    # Training block (accept a couple of alias keys)
    vf_lr = float(train.get("vf_lr", train.get("pi_v", 1e-3)))
    clip_coef = float(train.get("clip_coef", train.get("clip_coeff", 0.2)))

    train_kwargs = dict(
        steps_per_epoch=int(train["steps_per_epoch"]),
        epochs=int(train["epochs"]),
        gamma=float(train["gamma"]),
        lam=float(train["lam"]),
        pi_lr=float(train["pi_lr"]),
        vf_lr=vf_lr,
        update_epochs=int(train["update_epochs"]),
        minibatch_size=int(train["minibatch_size"]),
        clip_coef=clip_coef,
        target_kl=float(train["target_kl"]),
        vf_coef=float(train["vf_coef"]),
        max_ep_len=int(train["max_ep_len"]),
        pi_n_layers=int(train["pi_n_layers"]),
        v_n_layers=int(train["v_n_layers"]),
        pi_hidden=int(train["pi_hidden"]),
        v_hidden=int(train["v_hidden"]),
        pi_std=float(train["pi_std"]),
        pi_epsilon=float(train["pi_epsilon"]),
        greedy_decay=float(train["greedy_decay"]),
        termination_penalty=float(base["termination_penalty"]),  # keep available for a wrapper
    )
    return {"env": env_kwargs, "tokens": token_kwargs, "train": train_kwargs}
