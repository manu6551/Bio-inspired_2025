# cartpole_florian_env.py
# Gymnasium environment for the cart-pole with correct dynamics (Florian 2005/2007).
# References:
#   R. V. Florian, "Correct equations for the dynamics of the cart-pole system"
#   (Jul 11, 2005; updated Feb 10, 2007). Eqs. (20)–(24).
#   https://coneural.org/florian/papers/05_cart_pole.pdf

from __future__ import annotations
import math
from typing import Optional, Tuple, Union
import imageio.v2 as imageio
import os

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from cartpole_florian_env import CartPoleFlorianEnv

import matplotlib.pyplot as plt

ArrayLike = np.ndarray







def _sign(x: float) -> float:
    # sgn(0) = 0 so that friction vanishes at zero velocity, as in Coulomb model
    if x > 0:
        return 1.0
    if x < 0:
        return -1.0
    return 0.0

# ---------- CartPole with Golden Token ----------

class CartPoleFlorianTokensEnv(CartPoleFlorianEnv):
    """
    Same dynamics as CartPoleFlorianEnv, with a golden token on the track:
      - token_x ~ Uniform[token_spawn_low, token_spawn_high]
      - If |x_cart - token_x| <= token_radius (default 0.05 m), the token respawns.
      - Reward includes a penalty proportional to distance to the token:
            reward = base_reward - token_dist_coef * |x - token_x|
      - Visualization: token floats just above the ground and "spins".
    """

    def __init__(
        self,
        *args,
        token_spawn_low: float = -2.0,
        token_spawn_high: float =  2.0,
        token_radius: float = 0.05,          # 5 cm proximity to "collect"
        token_dist_coef: float = 0.6,        # penalty per meter of |x - token_x|
        token_collected_coef: float = 100.0,
        token_min_respawn_separation: float = 0.15,  # avoid instant re-collect
        token_height: float = 0.10,          # vertical offset above ground
        spin_hz: float = 2.0,                # visual spin frequency (Hz)
        token_progress_coef: float = 0.6,   # k in F = k*(Φ(s')*γ - Φ(s))
        shaping_gamma: float = 0.99,        # γ in the shaping term
        distance_exponent: float = 0.5,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert token_spawn_low < token_spawn_high

        self.token_spawn_low = float(token_spawn_low)
        self.token_spawn_high = float(token_spawn_high)
        self.token_radius = float(token_radius)
        self.token_dist_coef = float(token_dist_coef)
        self.token_min_respawn_separation = float(token_min_respawn_separation)
        self.token_collected_coef = float(token_collected_coef)
        self.token_height = float(token_height)
        self.spin_hz = float(spin_hz)

        self.token_progress_coef = float(token_progress_coef)
        self.shaping_gamma = float(shaping_gamma)
        self._prev_token_distance: float = 0.0
        self.distance_exponent = float(distance_exponent)

        self.token_x: float = 0.0
        self._time_s: float = 0.0  # for spin animation

        # coin drawing cache
        self._coin_patch = None

        hi_big = np.finfo(np.float32).max
        low = np.array([-hi_big, -hi_big, -hi_big, -hi_big, self.token_spawn_low], dtype=np.float32)
        high = np.array([ hi_big,  hi_big,  hi_big,  hi_big, self.token_spawn_high], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.token_locations = []

    # --- add/override this helper ---
    def _get_obs(self) -> np.ndarray:
        """Return 5-D observation including token position."""
        assert self.state is not None
        x, xd, th, thd = self.state.astype(np.float32)
        return np.array([x, xd, th, thd, np.float32(self.token_x)], dtype=np.float32)
    
    # --- set token locations --- 
    def set_token_locations(self, locations):
        self.token_locations = locations

    # ----- token utils -----

    def _respawn_token(self, avoid_x: Optional[float] = None):

        if self.token_locations != []:
            self.token_x = self.token_locations[0]
            self.token_locations.pop(0)
            print(f"Token location: {self.token_x}")

        """Sample a new token position, optionally keeping it away from avoid_x."""
        for _ in range(50):
            x = self._rng.uniform(self.token_spawn_low, self.token_spawn_high)
            if avoid_x is None or abs(x - avoid_x) >= self.token_min_respawn_separation:
                self.token_x = float(x)
                return
        # Fallback if unlucky sampling
        self.token_x = float(self._rng.uniform(self.token_spawn_low, self.token_spawn_high))

    # --- update reset to return the 5-D obs ---
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        self._respawn_token(avoid_x=float(obs[0]))
        self._time_s = 0.0
        x = float(self.state[0])
        self._prev_token_distance = abs(x - self.token_x)
        return self._get_obs(), info   # <-- return 5-D obs

    # --- update step to return the 5-D obs ---
    def step(self, action: Union[int, float, ArrayLike]):
        # Run base dynamics & base reward (uses 4-D obs internally)
        _, base_reward, terminated, truncated, info = super().step(action)

        # Animation time
        self._time_s += self.dt

        # Current distance to token (before any respawn)
        x = float(self.state[0])
        dist = abs(x - self.token_x)
        collected = dist <= self.token_radius

        # Potential-based progress shaping: Φ(s) = -|x - token_x|
        progress_bonus = -self.token_progress_coef * (dist)**(self.distance_exponent) #self.token_progress_coef * ((self._prev_token_distance)**(1/2) - self.shaping_gamma * (dist)**(1/2))
        collected_bonus = self.token_collected_coef if collected else 0.0
        reward = float(base_reward) + float(progress_bonus) + float(collected_bonus)

        # Respawn AFTER computing shaping, then update tracker
        if collected:
            self._respawn_token(avoid_x=x)
            self._prev_token_distance = abs(x - self.token_x)

        else:
            self._prev_token_distance = dist

        info.update(
            token_x=float(self.token_x),
            token_distance=float(dist),
            token_collected=bool(collected),
        )

        # Return our 5-D observation (ignore the 4-D obs from super())
        return self._get_obs(), reward, terminated, truncated, info

    # ----- rendering with spinning/floating token -----
    def render(self):
        if self.render_mode is None:
            return

        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse

        # init figure/axes like parent
        if self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=(6, 2.5))
            self.ax.set_xlim(-2.8, 2.8)
            self.ax.set_ylim(-0.6, 1.2)
            self.ax.set_aspect("equal")
            self.ax.get_yaxis().set_visible(False)
            self.ax.set_title("CartPole (Florian dynamics) + Token")

        # Clear and redraw base scene (track/cart/pole)
        self.ax.cla()
        self.ax.set_xlim(-2.8, 2.8)
        self.ax.set_ylim(-0.6, 1.2)
        self.ax.get_yaxis().set_visible(False)

        # --- draw base (same as parent) ---
        x, _, th, _ = self.state
        cart_y = 0.0
        cart_w, cart_h = 0.4, 0.2
        track_y = cart_y - 0.1
        # track
        self.ax.axhline(y=track_y, xmin=0, xmax=1, linewidth=2)
        # cart
        cart = plt.Rectangle((x - cart_w / 2, cart_y - cart_h / 2), cart_w, cart_h, fill=True, alpha=0.6)
        self.ax.add_patch(cart)
        # pole
        px = x + self.l * 2 * math.sin(th)
        py = cart_y + self.l * 2 * math.cos(th)
        self.ax.plot([x, px], [cart_y, py], linewidth=3)
        self.ax.plot(px, py, "o", markersize=6)
        # thresholds
        self.ax.axvline(self.x_threshold, color="k", linestyle="--", linewidth=1)
        self.ax.axvline(-self.x_threshold, color="k", linestyle="--", linewidth=1)

        # --- draw the spinning token ---
        # Flip illusion: make the coin look like it's spinning by oscillating its width
        # (like a coin turning edge-on). Also make it float slightly above the ground.
        t = self._time_s
        phase = 2.0 * math.pi * self.spin_hz * t
        coin_diam = 0.12        # visual diameter (m) on screen
        coin_w = coin_diam * (0.25 + 0.75 * abs(math.cos(phase)))  # thin when edge-on
        coin_h = coin_diam
        coin_y = track_y + self.token_height + 0.02 * math.sin(phase * 0.5)  # tiny bob
        coin_x = self.token_x

        coin = Ellipse(
            (coin_x, coin_y),
            width=coin_w,
            height=coin_h,
            facecolor=(1.0, 0.84, 0.0),   # golden
            edgecolor=(0.9, 0.6, 0.0),
            linewidth=2.0,
            alpha=0.95,
        )
        self.ax.add_patch(coin)

        # Optional sparkle line to enhance spin feeling
        glint_x = coin_x + 0.5 * coin_w * math.cos(phase)
        self.ax.plot([glint_x, glint_x], [coin_y - 0.3 * coin_h, coin_y + 0.3 * coin_h], alpha=0.25)

        # Finish frame
        self.fig.canvas.draw()
        if self.render_mode == "human":
            plt.pause(0.001)
        elif self.render_mode == "rgb_array":
            w, h = self.fig.canvas.get_width_height()
            img = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8).reshape((h, w, 3))
            return img
        
    def close(self):
        """Close the Matplotlib figure cleanly."""
        if self.fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self.fig)
            self.fig, self.ax = None, None
            self._coin_patch = None

    def render_from_states(
        self,
        states: np.ndarray,
        max_frames: int | None = None,          # limit number of frames
        fname: str = "trajectory.mov",          # QuickTime-friendly; ".mov" enforced if missing
        fps: int = 50,
        l: float = 0.5,                          # pole half-length (pole length = 2l)
        x_threshold: float = 2.4,
        cart_w: float = 0.4,
        cart_h: float = 0.2,
        dpi: int = 120,
        show_bounds: bool = True,
        
        overlay_text: bool = True,
    ):
        """
        Render tokenized cart-pole states with Matplotlib and save to videos/<fname> (MOV/ProRes).
        - states: [T, 4] with (x, xdot, theta, thetadot)
        - Simulates token respawn offline using the env's token parameters.
        - Streams frames directly to disk (no large in-memory list).
        """
        # Output path (.mov for QuickTime)
        os.makedirs("videos", exist_ok=True)
        root, ext = os.path.splitext(fname)
        if ext.lower() != ".mov":
            ext = ".mov"
        out_path = os.path.join("videos", root + ext)

        # Headless-safe Matplotlib
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse
        import imageio.v2 as imageio  # uses ffmpeg under the hood

        # Accept torch or numpy
        if hasattr(states, "detach"):
            states = states.detach().to("cpu").numpy()
        states = np.asarray(states, dtype=np.float64)
        if states.ndim != 2 or states.shape[1] < 4:
            raise ValueError("states must be [T, 4] with columns [x, xdot, theta, thetadot].")

        T = states.shape[0] if max_frames is None else min(int(max_frames), states.shape[0])
        xs = states[:T, 0]

        # View limits to cover thresholds & motion
        xpad = 0.6
        xlim = max(float(np.max(np.abs(xs)) + xpad), x_threshold + 0.4, 2.8)

        # Figure & static elements
        fig, ax = plt.subplots(figsize=(6, 2.5), dpi=dpi)
        ax.set_xlim(-xlim, xlim)
        ax.set_ylim(-0.6, 1.2)
        ax.set_aspect("equal")
        ax.get_yaxis().set_visible(False)
        ax.set_title("CartPole + Token (from states)")

        track_y = -0.1
        ax.plot([-xlim, xlim], [track_y, track_y], linewidth=2)
        if show_bounds:
            ax.axvline(x_threshold, linestyle="--", linewidth=1)
            ax.axvline(-x_threshold, linestyle="--", linewidth=1)

        # Dynamic artists: cart, pole, bob, token (ellipse), glint
        cart = plt.Rectangle((0, -cart_h/2), cart_w, cart_h, fill=True, alpha=0.6)
        ax.add_patch(cart)
        (pole_line,) = ax.plot([0, 0], [0, 0], linewidth=3)
        (bob_point,) = ax.plot([0], [0], "o", markersize=6)
        (glint_line,) = ax.plot([0, 0], [0, 0], alpha=0.25)

        time_text = ax.text(0.02, 0.92, "", transform=ax.transAxes, ha="left", va="top") if overlay_text else None

        # Token: initialize from current env value if valid; otherwise sample
        if hasattr(self, "token_x") and (self.token_spawn_low <= self.token_x <= self.token_spawn_high):
            token_x = float(self.token_x)
        else:
            token_x = float(self._rng.uniform(self.token_spawn_low, self.token_spawn_high))

        coin_diam = 0.12  # visual diameter
        coin = Ellipse((token_x, track_y + self.token_height), width=coin_diam, height=coin_diam,
                    facecolor=(1.0, 0.84, 0.0), edgecolor=(0.9, 0.6, 0.0), linewidth=2.0, alpha=0.95)
        ax.add_patch(coin)

        # Writer: QuickTime-friendly ProRes 422
        writer = imageio.get_writer(
            out_path,
            format="FFMPEG",
            mode="I",
            fps=fps,
            codec="prores_ks",
            ffmpeg_params=["-profile:v", "3", "-pix_fmt", "yuv422p10le"],
        )

        try:
            for t in range(T):
                x, _, th, _, _ = states[t]

                # Update cart & pole
                cart.set_xy((x - cart_w/2, 0.0 - cart_h/2))
                px = x + 2 * l * math.sin(th)
                py = 0.0 + 2 * l * math.cos(th)
                pole_line.set_data([x, px], [0.0, py])
                bob_point.set_data([px], [py])

                # Token respawn if collected
                if abs(x - token_x) <= self.token_radius:
                    # sample new token away from the cart
                    for _ in range(50):
                        trial = self._rng.uniform(self.token_spawn_low, self.token_spawn_high)
                        if abs(trial - x) >= self.token_min_respawn_separation:
                            token_x = float(trial)
                            break
                    else:
                        token_x = float(self._rng.uniform(self.token_spawn_low, self.token_spawn_high))

                # Token spin + float animation (time from env dt)
                t_s = t * self.dt
                phase = 2.0 * math.pi * self.spin_hz * t_s
                coin_w = coin_diam * (0.25 + 0.75 * abs(math.cos(phase)))
                coin_h = coin_diam
                coin_y = track_y + self.token_height + 0.02 * math.sin(phase * 0.5)
                coin.center = (token_x, coin_y)
                coin.width = coin_w
                coin.height = coin_h

                glint_x = token_x + 0.5 * coin_w * math.cos(phase)
                glint_line.set_data([glint_x, glint_x], [coin_y - 0.3 * coin_h, coin_y + 0.3 * coin_h])

                if time_text is not None:
                    time_text.set_text(f"t={t:04d}  x={x:+.2f}  θ={th:+.2f} rad   token={token_x:+.2f}")

                # Rasterize this frame
                fig.canvas.draw()
                w, h = fig.canvas.get_width_height()
                frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
                writer.append_data(frame)
        finally:
            writer.close()
            plt.close(fig)

        print(f"Saved video to {out_path}")


# ---------- Registration helper for the tokens env ----------
def register_cartpole_florian_tokens(id: str = "CartPoleFlorianTokens-v0", **kwargs):
    """
    Register the tokenized cart-pole environment.
    Example:
        from cartpole_florian_env import register_cartpole_florian_tokens
        register_cartpole_florian_tokens()
        import gymnasium as gym
        env = gym.make("CartPoleFlorianTokens-v0", render_mode="human")
    """
    if id in gym.envs.registry:
        del gym.envs.registry[id]

    gym.register(
        id=id,
        entry_point="cartpole_florian_tokens_env:CartPoleFlorianTokensEnv",  # adjust module if moved
        kwargs=kwargs,
    )
