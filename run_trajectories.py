# run_trajectory_and_video.py
from __future__ import annotations
import os, argparse, numpy as np, torch, gymnasium as gym

# --- use YOUR training classes ---
from train_ppo import CategoricalPolicy, EpsilonGreedyPolicy, PPOConfig  # adjust import if your file is named differently

MODEL_NAMES = ["base_config", "friction", "high_exponent", "low_penalty", "low_reward"]
TOKEN_POSITIONS = []

def unique_in_order(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def read_toml(path: str):
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    with open(path, "rb") as f:
        return tomllib.load(f)

def register_env_from_toml(env_name: str):
    spec = read_toml(os.path.join("env_configs", f"{env_name}.toml"))
    env_id = spec.get("env_id", "CartPoleFlorianTokens-v0")
    base   = spec.get("env", {}).get("base", {})
    tokens = spec.get("env", {}).get("tokens", {})

    mu_c = float(base.get("mu_c", 0.0))
    mu_p = float(base.get("mu_p", 0.0))
    force_mag = float(base.get("max_N", base.get("max_n", 10.0)))
    x_threshold = float(base.get("x_th", 2.4))
    theta_th_deg = float(base.get("theta_th_deg", base.get("theta_th", 20.0)))
    theta_threshold_radians = float(np.deg2rad(theta_th_deg))

    try:
        from cartpole_florian_tokens_env import register_cartpole_florian_tokens
        register_cartpole_florian_tokens(
            mu_c=mu_c, mu_p=mu_p, force_mag=force_mag,
            x_threshold=x_threshold, theta_threshold_radians=theta_threshold_radians,
            token_dist_coef=float(tokens.get("token_dist_coef", 0.6)),
            token_collected_coef=float(tokens.get("token_collected_coef", 100.0)),
        )
    except Exception:
        from cartpole_florian_env import register_cartpole_florian
        register_cartpole_florian(
            mu_c=mu_c, mu_p=mu_p, force_mag=force_mag,
            x_threshold=x_threshold, theta_threshold_radians=theta_threshold_radians,
        )
        env_id = "CartPoleFlorian-v0"

    return env_id

def build_policy_like_train(env: gym.Env, cfg: PPOConfig):
    obs_dim = int(np.prod(env.observation_space.shape))
    hidden = tuple([cfg.pi_hidden] * cfg.pi_n_layers)

    if isinstance(env.action_space, gym.spaces.Discrete):
        pi = CategoricalPolicy(obs_dim, env.action_space.n, hidden_sizes=hidden)
        is_discrete = True
    elif isinstance(env.action_space, gym.spaces.Box):
        act_dim = int(np.prod(env.action_space.shape))
        pi = EpsilonGreedyPolicy(
            obs_dim, act_dim, hidden_sizes=hidden,
            std=cfg.pi_std, epsilon=0.0,  # no exploration at rollout
            uniform_low=env.action_space.low, uniform_high=env.action_space.high
        )
        if hasattr(pi, "set_epsilon"):
            pi.set_epsilon(0.0)
        is_discrete = False
    else:
        raise NotImplementedError("Only Discrete and Box action spaces supported.")
    pi.eval()
    return pi, is_discrete

def load_cfg_and_policy(model_name: str, env: gym.Env):
    model_path = os.path.join("models", f"{model_name}.pt")
    print(f"Loading model from {model_path}")
    payload = torch.load(model_path, map_location="cpu", weights_only = False)

    # Prefer saved cfg if present; fall back to defaults
    if "cfg" in payload and isinstance(payload["cfg"], dict):
        cfg = PPOConfig(**{k: payload["cfg"][k]
                           for k in PPOConfig.__dataclass_fields__.keys()
                           if k in payload["cfg"]})
    else:
        cfg = PPOConfig()

    pi, is_discrete = build_policy_like_train(env, cfg)

    sd = payload.get("pi_state_dict")
    if sd is None:
        raise ValueError(f"{model_path} missing 'pi_state_dict'")
    pi.load_state_dict(sd, strict=False)
    return cfg, pi, is_discrete

def greedy_action(pi, obs, is_discrete, act_space):
    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        if is_discrete:
            logits = pi.net(obs_t)
            return int(torch.argmax(logits, dim=-1).item())
        mu = pi.net(obs_t).cpu().numpy().squeeze()
        return np.clip(mu, act_space.low, act_space.high).astype(np.float32)

def run_trajectory_and_save(env_name: str, model_name: str, seed: int = 42,
                            video_ext: str = "mov", max_seconds: float | None = None):
    env_id = register_env_from_toml(env_name)
    env = gym.make(env_id)

    cfg, pi, is_discrete = load_cfg_and_policy(model_name, env)

    global TOKEN_POSITIONS

    # --- rollout one episode (greedy) ---
    obs_list, act_list, rew_list = [], [], []
    if TOKEN_POSITIONS != []:
        env.unwrapped.set_token_locations([p for p in TOKEN_POSITIONS])
        print(f"Setting token locations: {TOKEN_POSITIONS}")
    else:
        print(f"No token locations for now!!!!! ")
    o, _ = env.reset(seed=seed)
    done = False
    t = 0
    while not done:
        obs_list.append(np.asarray(o, dtype=np.float32))
        a = greedy_action(pi, o, is_discrete, env.action_space)
        act_list.append(a)
        o, r, term, trunc, _ = env.step(a if is_discrete else a.astype(np.float32))
        rew_list.append(float(r))
        done = term or trunc

        t += 1
        if t >= 3000:
            break

    obs_arr = np.stack(obs_list, axis=0)
    if TOKEN_POSITIONS == []:
        TOKEN_POSITIONS = list(unique_in_order(obs_arr[:, -1]))
        print(f"Token locations: {TOKEN_POSITIONS}")

    # --- save trajectory tensors ---
    out_dir = os.path.join("results", env_name)
    os.makedirs(out_dir, exist_ok=True)
    traj_path = os.path.join(out_dir, f"{model_name}.pt")
    torch.save(
        {
            "env_id": env_id,
            "env_name": env_name,
            "model_name": model_name,
            "observations": np.stack(obs_list, axis=0),  # [T, obs_dim]
            "actions": np.array(act_list, dtype=np.int64 if is_discrete else np.float32),
            "rewards": np.asarray(rew_list, dtype=np.float32),
            "is_discrete": is_discrete,
        },
        traj_path
    )
    print(f"Saved trajectory to {traj_path} (T={len(obs_list)})")

    # --- render video via env.render_from_states ---
    # Build the states tensor. Your renderer accepts torch tensors and infers T.
    states = torch.as_tensor(np.stack(obs_list, axis=0), dtype=torch.float32)

    # Choose fps consistent with env step time (dt) when possible
    dt = float(getattr(env.unwrapped, "dt", 0.02))
    fps = int(round(1.0 / dt)) if dt > 0 else int(env.unwrapped.metadata.get("render_fps", 50))

    # Optional cap on length (frames)
    max_frames = None
    if max_seconds is not None:
        max_frames = int(round(max_seconds * fps))

    # Ask the env to write; it will place the file under "videos/" and force ".mov"
    # Pass a path that includes env/model; the env will prepend "videos/"
    os.makedirs(f"videos/{env_name}", exist_ok=True)
    requested_rel = f"{env_name}/{model_name}.{video_ext}"
    env.unwrapped.render_from_states(states, max_frames=max_frames, fname=requested_rel, fps=fps)

    '''
    # Compute actual generated path (renderer forces .mov and prefix "videos/")
    gen_path = os.path.join("final_videos", env_name, f"{model_name}.mov")

    # Move it to final_videos/<env_name>/<model_name>.<ext>
    os.makedirs(os.path.join("final_videos", env_name), exist_ok=True)
    final_ext = ".mov"  # renderer enforces .mov no matter what was requested
    final_path = os.path.join("final_videos", env_name, f"{model_name}{final_ext}")
    try:
        import shutil
        shutil.move(gen_path, final_path)
    except Exception as e:
        print(f"Warning: could not move {gen_path} → {final_path}: {e}")
        final_path = gen_path  # fall back to the original path

    print(f"Saved video to {final_path}")
    env.close()
    '''
    return traj_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-name", required=True, help="env_configs/<env_name>.toml (without .toml)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--video-ext", type=str, default="mov", help="requested extension; env forces .mov")
    ap.add_argument("--max-seconds", type=float, default=60, help="cap video length (e.g., 40)")
    args = ap.parse_args()

    for m in MODEL_NAMES:
        run_trajectory_and_save(args.env_name, m, seed=args.seed,
                                video_ext=args.video_ext, max_seconds=args.max_seconds)

if __name__ == "__main__":
    main()
