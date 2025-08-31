# save_minimal.py
from __future__ import annotations
import os
from typing import Dict, Any
import numpy as np
import torch

def _to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _concat_safe(old, new, axis=0):
    old = _to_np(old)
    new = _to_np(new)
    # promote scalars to 1D
    if old.ndim == 0: old = old.reshape(1)
    if new.ndim == 0: new = new.reshape(1)
    # if shapes match on all non-concat axes, concatenate along axis
    if (old.ndim == new.ndim
        and all((i == axis) or (old.shape[i] == new.shape[i]) for i in range(old.ndim))):
        return np.concatenate([old, new], axis=axis)
    # fallback: flatten both and append as 1D
    return np.concatenate([old.reshape(-1), new.reshape(-1)], axis=0)

def save_or_concat_models_and_vectors(
    save_model: bool, 
    path: str,
    pi: torch.nn.Module,
    vf: torch.nn.Module,
    vectors: Dict[str, Any] | None = None,
    pi_opt: torch.optim.Optimizer | None = None,
    vf_opt: torch.optim.Optimizer | None = None,
    axis: int = 0,   # which axis to concatenate on when shapes allow
) -> None:
    """
    Create or update a single .pt file at `path`.
      - Always overwrites model/optimizer states with the latest.
      - For `vectors`, if the file exists and has previous vectors, concatenate them.
      - Concats along `axis` when shapes are compatible; otherwise flattens and appends.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # Load existing payload if present
    prev = None
    if os.path.exists(path):
        try:
            prev = torch.load(path, map_location="cpu", weights_only = False)
        except Exception  as e:
            prev = None


    if save_model:
        # Base payload (latest models always win)
        payload = {
            "pi_state_dict": pi.state_dict(),
            "vf_state_dict": vf.state_dict(),
        }
        if pi_opt is not None:
            payload["pi_opt_state_dict"] = pi_opt.state_dict()
        if vf_opt is not None:
            payload["vf_opt_state_dict"] = vf_opt.state_dict()
    else:
        # Base payload (latest models always win)
        payload = {
            "pi_state_dict": prev["pi_state_dict"],
            "vf_state_dict": prev["vf_state_dict"],
        }
        if pi_opt is not None:
            payload["pi_opt_state_dict"] = prev["pi_opt_state_dict"],
        if vf_opt is not None:
            payload["vf_opt_state_dict"] = prev["vf_opt_state_dict"],


    # Handle vectors (concatenate with previous if available)
    new_vecs = {}
    for k, v in vectors.items():
        v_np = _to_np(v)
        if prev:
            prev["vectors"][k].append(v_np)
            new_vecs[k] = prev["vectors"][k]
        else:
            new_vecs[k] = [v_np]

    if new_vecs:
        payload["vectors"] = new_vecs

    #print(payload["vectors"])

    # Atomic-ish write
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)