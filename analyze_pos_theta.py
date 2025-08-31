import torch
import numpy as np
import matplotlib.pyplot as plt

# ---------------- load data ----------------
mode = "frictionless"
models = ["base_config", "low_reward", "friction", "low_penalty"]

observations = {}
for m in models:
    path = f"results/{mode}/{m}.pt"
    info = torch.load(path, map_location="cpu", weights_only=False)
    observations[m] = info["observations"]  # assumed shape [T, D]

def to_np(a):
    if torch.is_tensor(a):
        return a.detach().cpu().numpy()
    return np.asarray(a)

# Fix: use v (not b) and don't wrap in a list
xs =        {k: to_np(v)[:, 0] for k, v in observations.items()}
thetas =    {k: to_np(v)[:, 2] for k, v in observations.items()}
coin_pos =  {k: to_np(v)[:, -1] for k, v in observations.items()}

# ---------------- global limits so all plots align ----------------
T_max = max(len(x) for x in xs.values())  # common x-axis length (time steps)

# y-lims for column 1 (x & coin position on same axis)
x_all_min = min(np.min(arr) for arr in xs.values())
x_all_max = max(np.max(arr) for arr in xs.values())
c_all_min = min(np.min(arr) for arr in coin_pos.values())
c_all_max = max(np.max(arr) for arr in coin_pos.values())
y1_min = min(x_all_min, c_all_min)
y1_max = max(x_all_max, c_all_max)
margin1 = 0.05 * (y1_max - y1_min + 1e-9)
y1 = (y1_min - margin1, y1_max + margin1)

# y-lims for column 2 (theta)
th_all_min = min(np.min(arr) for arr in thetas.values())
th_all_max = max(np.max(arr) for arr in thetas.values())
margin2 = 0.05 * (th_all_max - th_all_min + 1e-9)
y2 = (th_all_min - margin2, th_all_max + margin2)

# ---------------- plotting ----------------
fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(12, 14), sharex='col', constrained_layout=True)

for i, m in enumerate(models):
    t = np.arange(len(xs[m]))

    # left column: x(t) + coin position line
    ax_l = axes[i, 0]
    ax_l.plot(t, xs[m], label="x(t)")
    # coin position as a piecewise-constant line
    ax_l.step(t, coin_pos[m], where="post", alpha=0.8, linestyle="--", label="coin x")
    ax_l.set_ylim(y1)
    ax_l.set_xlim(0, T_max - 1)
    ax_l.grid(True, alpha=0.3)
    if i == 0:
        ax_l.set_title("Cart position vs time (with coin position)")
        ax_l.legend(loc="upper right", fontsize=8)
    ax_l.set_ylabel(m)

    # right column: theta(t) + vertical lines at "catch" (coin respawn)
    ax_r = axes[i, 1]
    ax_r.plot(t, thetas[m], label=r"$\theta(t)$")
    # detect coin respawns: when coin position changes
    cp = coin_pos[m]
    catch_idxs = np.where(np.diff(cp) != 0)[0] + 1  # indices where new coin appears
    for idx in catch_idxs:
        ax_r.axvline(idx, linestyle="--", linewidth=0.9, alpha=0.8)  # marks a catch
    ax_r.set_ylim(y2)
    ax_r.set_xlim(0, T_max - 1)
    ax_r.grid(True, alpha=0.3)
    if i == 0:
        ax_r.set_title("Pole angle vs time (dashed lines = coin caught)")

# common x-labels
axes[-1, 0].set_xlabel("time step")
axes[-1, 1].set_xlabel("time step")

# optional: common y-labels per column
fig.text(0.04, 0.5, "models", va="center", rotation="vertical")
fig.text(0.27, 0.96, "x & coin position", ha="center")
fig.text(0.73, 0.96, r"$\theta$", ha="center")

plt.show()
