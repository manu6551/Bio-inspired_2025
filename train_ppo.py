# ppo.py
# Proximal Policy Optimization (PPO, clip) in PyTorch.
# - Discrete: Categorical policy
# - Continuous: ε-greedy mixture policy ((1-ε)N(μ,σ) + ε Uniform(low,high))
# - GAE(λ), advantage normalization, minibatch SGD, target-KL early stop
#
# If using the Florian env:
#   from cartpole_florian_env import register_cartpole_florian
#   register_cartpole_florian()

from __future__ import annotations
import argparse
import math
from dataclasses import dataclass
from typing import Tuple, Sequence, Union
import sys
from config_io import load_spec
import os

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal, Independent, Bernoulli

import save_model as sv

from debug_utils import dump_env_params, dump_ppo_params


# ------------------ utils ------------------

def mlp(sizes: Tuple[int, ...]) -> nn.Sequential:
    """[Linear, ReLU]* + final Linear (no activation)."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU(inplace=True))
    net = nn.Sequential(*layers)

    # Kaiming initialization for hidden-ReLU layers, Xavier for last
    for k, m in enumerate(net):
        if isinstance(m, nn.Linear):
            is_last = (k == len(net) - 1) or not (k + 1 < len(net) and isinstance(net[k + 1], nn.ReLU))
            if is_last:
                nn.init.xavier_uniform_(m.weight)
            else:
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return net


def discount_cumsum(x: np.ndarray, discount: float) -> np.ndarray:
    """y[t] = x[t] + discount*x[t+1] + discount^2*x[t+2] + ..."""
    y = np.zeros_like(x)
    run = 0.0
    for t in reversed(range(len(x))):
        run = x[t] + discount * run
        y[t] = run
    return y


# ------------------ policies ------------------

class CategoricalPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Sequence[int] = (64, 64)):
        super().__init__()
        self.net = mlp((obs_dim, *hidden_sizes, act_dim))

    def forward(self, obs: torch.Tensor):
        logits = self.net(obs)
        return Categorical(logits=logits)


class _NormalUniformMixture(torch.distributions.Distribution):
    """
    Mixture: (1-epsilon) * N(mu, std)  +  epsilon * Uniform(low, high)
    Event shape = (act_dim,), factorized across dims.
    """
    arg_constraints = {}
    has_rsample = False

    def __init__(self, mu: torch.Tensor, std: torch.Tensor,
                 low: torch.Tensor, high: torch.Tensor, eps: torch.Tensor):
        self.mu, self.std, self.low, self.high = mu, std, low, high
        self.eps = eps.clamp(0.0, 1.0)

        self._normal = Independent(Normal(mu, std), 1)  # sums log-probs over dims
        vol = torch.clamp(high - low, min=1e-12)
        self._log_u_const = -torch.sum(torch.log(vol), dim=-1)  # one scalar per batch

        super().__init__(batch_shape=self._normal.batch_shape, event_shape=self._normal.event_shape)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        probs = self.eps.expand(self._normal.batch_shape)
        mix = Bernoulli(probs=probs).sample(sample_shape)  
        x_n = self._normal.base_dist.sample(sample_shape)
        u = torch.rand(sample_shape + self.low.shape, device=self.low.device)
        x_u = self.low + (self.high - self.low) * u
        mix_e = mix.unsqueeze(-1).expand_as(x_n)
        return torch.where(mix_e.bool(), x_u, x_n)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        log_pn = self._normal.log_prob(value)                  
        inside = ((value >= self.low) & (value <= self.high)).all(dim=-1)
        log_pu = torch.where(inside, self._log_u_const, torch.full_like(log_pn, -math.inf))
        a = torch.log1p(-self.eps) + log_pn
        b = torch.log(self.eps + 1e-12) + log_pu
        return torch.logaddexp(a, b)


class EpsilonGreedyPolicy(nn.Module):
    """
    Continuous eps-uniform exploration policy:
      π(a|s) = (1-epsilon) N(mu(s), std) + eps Uniform([low, high])   (factorized across dims)
    """
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
        std: Union[float, Sequence[float]] = 0.3,
        epsilon: float = 0.1,
        uniform_low: Union[float, Sequence[float]] = -1.0,
        uniform_high: Union[float, Sequence[float]] = 1.0,
    ):
        super().__init__()
        self.act_dim = act_dim
        self.net = mlp((obs_dim, *hidden_sizes, act_dim))

        std_arr = torch.as_tensor(std, dtype=torch.float32).repeat(act_dim) if isinstance(std, float) \
                  else torch.as_tensor(std, dtype=torch.float32)
        low_arr = torch.as_tensor(uniform_low, dtype=torch.float32).repeat(act_dim) if isinstance(uniform_low, float) \
                  else torch.as_tensor(uniform_low, dtype=torch.float32)
        high_arr = torch.as_tensor(uniform_high, dtype=torch.float32).repeat(act_dim) if isinstance(uniform_high, float) \
                   else torch.as_tensor(uniform_high, dtype=torch.float32)
        assert std_arr.shape[-1] == act_dim and low_arr.shape[-1] == act_dim and high_arr.shape[-1] == act_dim

        self.register_buffer("std", std_arr)
        self.register_buffer("low", low_arr)
        self.register_buffer("high", high_arr)
        self.register_buffer("epsilon", torch.tensor(float(epsilon), dtype=torch.float32))

    @torch.no_grad()
    def set_epsilon(self, eps: float):
        self.epsilon.fill_(float(eps))

    def forward(self, obs: torch.Tensor) -> _NormalUniformMixture:
        mu = self.net(obs)
        return _NormalUniformMixture(
            mu=mu,
            std=self.std.expand_as(mu),
            low=self.low.expand_as(mu),
            high=self.high.expand_as(mu),
            eps=self.epsilon.expand(mu.shape[:-1]),
        )


class ValueFunction(nn.Module):
    def __init__(self, obs_dim: int, hidden_sizes: Sequence[int] = (64, 64)):
        super().__init__()
        self.net = mlp((obs_dim, *hidden_sizes, 1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


# ------------------ PPO buffer ------------------
class PPOBuffer:
    """
    Flat buffer of length `size` (steps per epoch).
    Stores (s,a,r,v,logp) and computes GAE(λ) advantages + returns.
    """
    def __init__(self, obs_dim, act_dim, size, gamma=0.99, lam=0.95):
        self.obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((size, act_dim), dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.val_buf = np.zeros(size, dtype=np.float32)
        self.logp_buf = np.zeros(size, dtype=np.float32)

        self.adv_buf = np.zeros(size, dtype=np.float32)
        self.ret_buf = np.zeros(size, dtype=np.float32)
        self.coin_buf = np.zeros(size, dtype=np.float32)

        self.gamma, self.lam = gamma, lam
        self.ptr, self.path_start_idx, self.max_size = 0, 0, size

    def store(self, obs, act, rew, val, logp, collected_coin):
        assert self.ptr < self.max_size
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        self.coin_buf[self.ptr] = collected_coin

        self.ptr += 1

    def finish_path(self, last_val=0.0):
        """
        Call at trajectory end or epoch end. Bootstraps with last_val if truncated.
        """
        path = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path], last_val)
        vals = np.append(self.val_buf[path], last_val)

        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.adv_buf[path] = discount_cumsum(deltas, self.gamma * self.lam)
        self.ret_buf[path] = discount_cumsum(rews, self.gamma)[:-1]

        self.path_start_idx = self.ptr

    def get(self):
        #assert self.ptr == self.max_size, "Buffer must be full before calling get()."
        len = self.ptr
        self.ptr, self.path_start_idx = 0, 0

        # Advantage normalization
        adv = self.adv_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        data = dict(
            obs=torch.as_tensor(self.obs_buf, dtype=torch.float32),
            act=torch.as_tensor(self.act_buf, dtype=torch.float32),
            ret=torch.as_tensor(self.ret_buf, dtype=torch.float32),
            adv=torch.as_tensor(adv, dtype=torch.float32),
            logp=torch.as_tensor(self.logp_buf, dtype=torch.float32),
            len=len,
            rew=torch.as_tensor(self.logp_buf, dtype=torch.float32),
            coins= np.array(self.coin_buf),
        )
        return data


# ------------------ training ------------------
@dataclass
class PPOConfig:
    env_id: str = "CartPoleFlorianTokens-v0"
    seed: int = 1
    steps_per_epoch: int = 4096
    epochs: int = 200
    gamma: float = 0.99
    lam: float = 0.95

    # Optim
    pi_lr: float = 3e-4
    vf_lr: float = 1e-3
    update_epochs: int = 10           # policy/value update epochs per data batch
    minibatch_size: int = 256

    # PPO clip
    clip_coef: float = 0.2
    target_kl: float = 0.01
    vf_coef: float = 0.5
    vf_clip: bool = True              # clip value function updates

    # Misc
    max_ep_len: int = 1000
    device: str = "cpu"

    # Nets
    pi_n_layers: int = 2
    v_n_layers: int = 2
    pi_hidden: int = 64
    v_hidden: int = 64

    # Continuous policy (mixture ε-greedy)
    pi_std: float = 0.3
    pi_epsilon: float = 0.2
    greedy_decay: float = 0.99        # ε decay per epoch


def ppo(cfg, save_file):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if save_file is None:
        save_file = "last_model"
    
    # remove last config
    if os.path.exists(f"models/{save_file}.pt"):
        os.remove(f"models/{save_file}.pt") 
        
    env = gym.make(cfg.env_id)
    dump_env_params(env)
    print("\n")

    dump_ppo_params(cfg, env=env)
    print("\n")

    assert isinstance(env.observation_space, gym.spaces.Box)
    obs_dim = int(np.prod(env.observation_space.shape))

    act_space = env.action_space
    if isinstance(act_space, gym.spaces.Discrete):
        act_dim = 1
        is_discrete = True
    elif isinstance(act_space, gym.spaces.Box):
        act_dim = int(np.prod(act_space.shape))
        is_discrete = False
    else:
        raise NotImplementedError("Only Discrete and Box action spaces are supported.")

    hidden_pi = tuple([cfg.pi_hidden for _ in range(cfg.pi_n_layers)])
    hidden_v  = tuple([cfg.v_hidden  for _ in range(cfg.v_n_layers)])

    if is_discrete:
        pi = CategoricalPolicy(obs_dim, env.action_space.n, hidden_sizes=hidden_pi).to(cfg.device)
    else:
        pi = EpsilonGreedyPolicy(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_sizes=hidden_pi,
            std=cfg.pi_std,
            epsilon=cfg.pi_epsilon,
            uniform_low=env.action_space.low,
            uniform_high=env.action_space.high,
        ).to(cfg.device)

    vf = ValueFunction(obs_dim, hidden_sizes=hidden_v).to(cfg.device)

    pi_opt = torch.optim.Adam(pi.parameters(), lr=cfg.pi_lr)
    vf_opt = torch.optim.Adam(vf.parameters(), lr=cfg.vf_lr)

    buf = PPOBuffer(obs_dim, act_dim, cfg.steps_per_epoch + cfg.max_ep_len, gamma=cfg.gamma, lam=cfg.lam)

    def get_action_and_logp(obs_t: torch.Tensor):
        dist = pi(obs_t)
        a = dist.sample()
        logp = dist.log_prob(a)
        if is_discrete:
            return int(a.cpu().numpy()), logp.cpu().numpy().item()
        else:
            return a.cpu().numpy(), logp.cpu().numpy().item()

    def compute_logp(obs_t: torch.Tensor, act_t: torch.Tensor):
        dist = pi(obs_t)
        if is_discrete:
            return dist.log_prob(act_t.long().squeeze(-1))
        else:
            return dist.log_prob(act_t)

    o, _ = env.reset(seed=cfg.seed)

    best_save_value = -np.inf
    curr_save_value = None

    for epoch in range(cfg.epochs):

        # -------- collect one epoch of data (may have several trajectories) --------
        t = 0
        episode_lens = []
        timeout_list = 0
        done_list = 0
        ep_len = 0
        epoch_end_list = 0
        while True:
            obs_t = torch.as_tensor(o, dtype=torch.float32, device=cfg.device).unsqueeze(0)
            with torch.no_grad():
                v_t = vf(obs_t).cpu().numpy().item()
                a, logp_t = get_action_and_logp(obs_t)

            a_env = a if not is_discrete else int(a)
            if not is_discrete and isinstance(act_space, gym.spaces.Box):
                a_env = np.clip(a_env, act_space.low, act_space.high)

            next_o, r, terminated, truncated, info = env.step(a_env)
            collected_coin = info["token_collected"]
            done = terminated or truncated

            # Store
            a_store = np.atleast_1d(a_env).astype(np.float32)
            buf.store(o, a_store, r, v_t, logp_t, collected_coin)

            o = next_o
            ep_len += 1

            timeout = (ep_len == cfg.max_ep_len)
            epoch_end = (timeout or done) and (t >= cfg.steps_per_epoch - 1)
            if done or timeout or epoch_end:
                episode_lens.append(ep_len)
                ep_len = 0

                last_val = 0.0

                if (timeout or epoch_end) and not done:
                    with torch.no_grad():
                        last_val = vf(torch.as_tensor(o, dtype=torch.float32, device=cfg.device).unsqueeze(0)).cpu().numpy().item()
                buf.finish_path(last_val)

                #if done or timeout:
                o, _ = env.reset()

                if done:
                    done_list += 1
                if timeout:
                    timeout_list += 1
                if epoch_end:
                    epoch_end_list += 1
            

                if epoch_end:
                    break

            t += 1

        #print(f"Episode len: {max(episode_lens)}")
        #print(cfg.steps_per_epoch)
        #print(f"t: {t}  Done: {done_list}    Timeout: {timeout_list}    Epoch end: {epoch_end_list}")

        # -------- PPO updates --------
        data = buf.get()
        obs = data["obs"].to(cfg.device)
        act = data["act"].to(cfg.device)
        ret = data["ret"].to(cfg.device)
        adv = data["adv"].to(cfg.device)
        logp_old = data["logp"].to(cfg.device)
        rew = data["rew"].to(cfg.device)
        coins = data["coins"]

        #print(ret)

        cumulative_lens = np.cumsum(episode_lens)
        cumulative_lens = np.array([0] + list(cumulative_lens))

        #coins_per_episode = [np.sum(coins[cumulative_lens[i]:cumulative_lens[i + 1]]) for i in range(len(cumulative_lens) - 1)]
        ret_per_episode = [torch.sum(ret[cumulative_lens[i]:cumulative_lens[i + 1]]).item() for i in range(len(cumulative_lens) - 1)]
  

        n_steps = obs.shape[0]
        idxs = np.arange(n_steps)


        for _ in range(cfg.update_epochs):
            np.random.shuffle(idxs)
            for start in range(0, n_steps, cfg.minibatch_size):
                mb = idxs[start:start + cfg.minibatch_size]
                mb_obs = obs[mb]
                mb_act = act[mb]
                mb_adv = adv[mb]
                mb_ret = ret[mb]
                mb_logp_old = logp_old[mb]

                # New log-prob and ratio
                logp = compute_logp(mb_obs, mb_act)
                ratio = torch.exp(logp - mb_logp_old)

                # Policy loss (clipped surrogate)
                unclipped = ratio * mb_adv
                clipped = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * mb_adv
                loss_pi = -torch.mean(torch.min(unclipped, clipped))

                pi_opt.zero_grad()
                loss_pi.backward()
                pi_opt.step()

                # Value function loss (optionally clipped)
                v = vf(mb_obs)
                if cfg.vf_clip:
                    v_old = v.detach()
                    v_clipped = v_old + torch.clamp(v - v_old, -cfg.clip_coef, cfg.clip_coef)
                    vf_losses = torch.max((v - mb_ret) ** 2, (v_clipped - mb_ret) ** 2)
                    loss_v = 0.5 * vf_losses.mean()
                else:
                    loss_v = 0.5 * ((v - mb_ret) ** 2).mean()

                vf_opt.zero_grad()
                loss_v.backward()
                vf_opt.step()

            # Early stop by KL (average over all data once per epoch)
            with torch.no_grad():
                kl = (logp_old - compute_logp(obs, act)).mean().cpu().item()
            if kl > 1.5 * cfg.target_kl:
                break

        if (epoch + 1) % 50 == 0:
                env.unwrapped.render_from_states(obs, episode_lens[0], f"rollout_ppo_new_{epoch}.mp4")

        # eps decay for continuous policy
        if not is_discrete and hasattr(pi, "set_epsilon"):
            pi.set_epsilon(cfg.pi_epsilon * (cfg.greedy_decay ** (epoch + 1)))

        with torch.no_grad():
            #approx_kl = (logp_old - compute_logp(obs, act)).mean().cpu().item()
            clipfrac = (torch.abs(torch.exp(compute_logp(obs, act) - logp_old) - 1.0) > cfg.clip_coef).float().mean().cpu().item()
            v_loss = 0.5 * ((vf(obs) - ret) ** 2).mean().cpu().item()

        if curr_save_value is None:
            curr_save_value = torch.mean(rew).item() 
        else:
            curr_save_value = torch.mean(rew).item() * 0.1 + curr_save_value * 0.9
        #print(curr_save_value)
        if curr_save_value >= best_save_value:
            save_str = " | Saved!"
        else:
            save_str = ""
        print(f"Epoch {epoch+1:4d} | Reward {torch.mean(ret).item():.3f} | Vloss {v_loss:.3f} | Max Ep Len: {max(episode_lens)} | Mean coins: {curr_save_value:.3f} | Average Reward: {torch.mean(rew).item():.3f}" + save_str)

        info = {
                "lens": episode_lens,
                "obs": obs,
                "act": act,
                "adv": adv,
                "logp": logp_old,
                "rew": rew,
                "coins": coins
            }
        
        if curr_save_value >= best_save_value:
            best_save_value = curr_save_value
            save_model = True
        else:
            save_model = False

            
        sv.save_or_concat_models_and_vectors(
            save_model = save_model,
            path = f"models/{save_file}.pt",
            pi = pi,
            vf = vf,
            vectors = info,
            pi_opt = pi_opt,
            vf_opt = vf_opt,
        )

    env.close()


def parse():
    # --- stage 0: read only --config to allow file->defaults then CLI override ---
    p0 = argparse.ArgumentParser(add_help=False)
    p0.add_argument("--config", type=str, default=None,
                    help="Path to TOML spec (e.g., [config/]cartpole_ppo.toml)")
    args0, remaining = p0.parse_known_args()

    # --- main parser (env + tokens + training) ---
    p = argparse.ArgumentParser(parents=[p0])

    # Env registration params (base)
    p.add_argument("--mu-c", dest="mu_c", type=float, default=0.0,
                   help="Coulomb friction cart-track (mu_c)")
    p.add_argument("--mu-p", dest="mu_p", type=float, default=0.0,
                   help="Viscous friction at hinge (mu_p)")
    p.add_argument("--max-N", dest="force_mag", type=float, default=10.0,
                   help="Max |force| applied to cart")
    p.add_argument("--theta-th-deg", dest="theta_th_deg", type=float, default=20.0,
                   help="Termination angle threshold in DEGREES")
    p.add_argument("--x-th", dest="x_threshold", type=float, default=2.4,
                   help="Termination position threshold |x|")
    p.add_argument("--termination-penalty", type=float, default=-25.0,
                   help="Reward added once upon termination")

    # Tokenized env extras
    p.add_argument("--token-dist-coef", dest="token_dist_coef", type=float, default=0.6)
    p.add_argument("--token-collected-coef", dest="token_collected_coef", type=float, default=100.0)

    # Existing training + misc
    p.add_argument("--env-id", type=str, default="CartPoleFlorianTokens-v0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps-per-epoch", type=int, default=int(4 * 2048))
    p.add_argument("--epochs", type=int, default=1500)

    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)

    p.add_argument("--pi-lr", type=float, default=1e-3)
    p.add_argument("--vf-lr", type=float, default=1e-3)  # aka pi_v in your list
    p.add_argument("--update-epochs", type=int, default=10)
    p.add_argument("--minibatch-size", type=int, default=256)

    p.add_argument("--clip-coef", type=float, default=0.2)  # accepts clip_coeff via config
    p.add_argument("--target-kl", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--vf-clip", action="store_true")

    p.add_argument("--max-ep-len", type=int, default=2048)
    p.add_argument("--device", type=str, default="cpu")

    p.add_argument("--pi-n-layers", type=int, default=2)
    p.add_argument("--v-n-layers", type=int, default=2)
    p.add_argument("--pi-hidden", type=int, default=64)
    p.add_argument("--v-hidden", type=int, default=64)

    p.add_argument("--pi-std", type=float, default=0.3)
    p.add_argument("--pi-epsilon", type=float, default=0.2)
    p.add_argument("--greedy-decay", type=float, default=0.99)

    save_file = None

    # --- merge defaults from TOML if provided; CLI still overrides ---
    if args0.config:

        try:
            import tomllib  # py>=3.11
        except ModuleNotFoundError:
            import tomli as tomllib  # pip install tomli for py<=3.10

        save_file = args0.config

        with open(f"configs/" + args0.config + ".toml", "rb") as f:
            spec = tomllib.load(f)

        def lower(d):
            return {k.lower(): v for k, v in d.items()} if isinstance(d, dict) else {}

        env_base   = lower(spec.get("env", {}).get("base", {}))
        env_tokens = lower(spec.get("env", {}).get("tokens", {}))
        train      = lower(spec.get("train", {}))

        def pick(d, default, *keys):
            for k in keys:
                if k.lower() in d:
                    return d[k.lower()]
            return default

        # env defaults
        p.set_defaults(
            mu_c=float(pick(env_base, 0.0, "mu_c")),
            mu_p=float(pick(env_base, 0.0, "mu_p")),
            force_mag=float(pick(env_base, 10.0, "force_mag", "max_n", "max_n")),  # supports max_N/Max_n
            theta_th_deg=float(pick(env_base, 20.0, "theta_th_deg", "theta_th")),
            x_threshold=float(pick(env_base, 2.4, "x_th", "x_threshold")),
            termination_penalty=float(pick(env_base, -25.0, "termination_penalty")),
            token_dist_coef=float(pick(env_tokens, 0.6, "token_dist_coef")),
            token_collected_coef=float(pick(env_tokens, 100.0, "token_collected_coef")),
            distance_exponent=float(pick(env_tokens, 0.5, "distance_exponent"))
        )

        # training defaults (handle aliases: pi_v, clip_coeff)
        p.set_defaults(
            steps_per_epoch=int(pick(train, 4 * 2048, "steps_per_epoch")),
            epochs=int(pick(train, 1500, "epochs")),
            gamma=float(pick(train, 0.99, "gamma")),
            lam=float(pick(train, 0.95, "lam")),
            pi_lr=float(pick(train, 1e-3, "pi_lr")),
            vf_lr=float(pick(train, 1e-3, "vf_lr", "pi_v")),
            update_epochs=int(pick(train, 10, "update_epochs")),
            minibatch_size=int(pick(train, 256, "minibatch_size", "minibatch size")),
            clip_coef=float(pick(train, 0.2, "clip_coef", "clip_coeff")),
            target_kl=float(pick(train, 0.01, "target_kl")),
            vf_coef=float(pick(train, 0.5, "vf_coef")),
            max_ep_len=int(pick(train, 2048, "max_ep_len")),
            pi_n_layers=int(pick(train, 2, "pi_n_layers")),
            v_n_layers=int(pick(train, 2, "v_n_layers")),
            pi_hidden=int(pick(train, 64, "pi_hidden")),
            v_hidden=int(pick(train, 64, "v_hidden")),
            pi_std=float(pick(train, 0.3, "pi_std")),
            pi_epsilon=float(pick(train, 0.2, "pi_epsilon")),
            greedy_decay=float(pick(train, 0.99, "greedy_decay")),
        )

    # --- final parse (CLI overrides config) ---
    args = p.parse_args(remaining)

    # Build PPOConfig as before
    cfg = PPOConfig(
        env_id=args.env_id, seed=args.seed,
        steps_per_epoch=args.steps_per_epoch, epochs=args.epochs,
        gamma=args.gamma, lam=args.lam,
        pi_lr=args.pi_lr, vf_lr=args.vf_lr,
        update_epochs=args.update_epochs, minibatch_size=args.minibatch_size,
        clip_coef=args.clip_coef, target_kl=args.target_kl,
        vf_coef=args.vf_coef, vf_clip=args.vf_clip,
        max_ep_len=args.max_ep_len, device=args.device,
        pi_n_layers=args.pi_n_layers, v_n_layers=args.v_n_layers,
        pi_hidden=args.pi_hidden, v_hidden=args.v_hidden,
        pi_std=args.pi_std, pi_epsilon=args.pi_epsilon, greedy_decay=args.greedy_decay,
    )

    # Return env kwargs for registration (convert degrees -> radians here)
    env_kwargs = dict(
        mu_c=args.mu_c,
        mu_p=args.mu_p,
        force_mag=args.force_mag,
        x_threshold=args.x_threshold,
        theta_threshold_radians=float(np.deg2rad(args.theta_th_deg)),
        token_dist_coef=args.token_dist_coef,
        token_collected_coef=args.token_collected_coef,
        termination_penalty=args.termination_penalty,  # if you wrap it
        distance_exponent=args.distance_exponent,
    )
    return cfg, env_kwargs, save_file


if __name__ == "__main__":
    # If using the Florian env:
    #from cartpole_florian_env import register_cartpole_florian
    from cartpole_florian_tokens_env import register_cartpole_florian_tokens
    #cfg = parse()
    cfg, env_kwargs, save_file = parse()
    register_cartpole_florian_tokens(**env_kwargs)
    ppo(cfg, save_file)