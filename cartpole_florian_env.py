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

import matplotlib.pyplot as plt

ArrayLike = np.ndarray



def _sign(x: float) -> float:
    # sgn(0) = 0 so that friction vanishes at zero velocity, as in Coulomb model
    if x > 0:
        return 1.0
    if x < 0:
        return -1.0
    return 0.0


class CartPoleFlorianEnv(gym.Env):
    """
    Cart-pole environment with dynamics from:
        Florian (2005/2007): "Correct equations for the dynamics of the cart-pole system".
    Implements Eqs. (20)-(22) (general case) and (23)–(24) when mu_c = mu_p = 0.

    State: [x, xdot, theta, thetadot]
        x         : cart position (m)
        xdot      : cart velocity (m/s)
        theta     : pole angle (rad), 0 = upright
        thetadot  : pole angular velocity (rad/s)

    Action:
        - continuous: scalar force F in [-force_mag, +force_mag] (N)
        - discrete  : {0,1} mapped to {-force_mag, +force_mag} (N)

    Reward: +1 per step until termination (classic control style).
    Termination: |x| > x_threshold or |theta| > theta_threshold.

    Render: minimalist Matplotlib (supports render_mode="rgb_array" or "human").
    """

    metadata = {
        "render_modes": ["human", "rgb_array", None],
        "render_fps": 50,
    }

    def __init__(
        self,
        *,
        action_type: str = "continuous",     # "continuous" or "discrete"
        dt: float = 0.02,                    # seconds per step (integration step)
        integrator: str = "rk4",             # "euler" or "rk4"

        mc: float = 1.0,                     # cart mass (kg)
        mp: float = 0.1,                     # pole mass (kg)
        l: float = 0.5,                      # half-length of pole (m); pole length = 2l
        g: float = 9.8,                      # gravity (m/s^2); positive (Florian)
        mu_c: float = 0.0,                   # Coulomb friction coef. cart-track
        mu_p: float = 0.0,                   # viscous friction coef. at hinge
        force_mag: float = 10.0,             # action bound (N)

        # Termination thresholds (classic)
        x_threshold: float = 2.4,            # track half-length for termination (m)
        theta_threshold_radians: float = 30 * math.pi / 180,

        # termination penalty
        termination_penalty: float = -25,

        # Reset distribution
        init_angle_range: float = 0.05,      # uniform in [-range, range]
        init_vel_range: float = 0.05,
        
        # Rendering options
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        assert action_type in {"continuous", "discrete"}
        assert integrator in {"euler", "rk4"}

        self.dt = float(dt)
        self.integrator = integrator
        self.action_type = action_type

        # Physical params
        self.mc = float(mc)
        self.mp = float(mp)
        self.l = float(l)
        self.g = float(g)
        self.mu_c = float(mu_c)
        self.mu_p = float(mu_p)

        self.force_mag = float(force_mag)
        self.x_threshold = float(x_threshold)
        self.theta_threshold_radians = float(theta_threshold_radians)
        self.init_angle_range = float(init_angle_range)
        self.init_vel_range = float(init_vel_range)

        self.termination_penalty = termination_penalty

        # Spaces
        high = np.array(
            [
                np.finfo(np.float32).max,        # x (we still terminate by threshold)
                np.finfo(np.float32).max,        # xdot
                np.finfo(np.float32).max,        # theta
                np.finfo(np.float32).max,        # thetadot
            ],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        if action_type == "continuous":
            self.action_space = spaces.Box(
                low=np.array([-self.force_mag], dtype=np.float32),
                high=np.array([self.force_mag], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Discrete(2)

        self.render_mode = render_mode
        self.state: Optional[np.ndarray] = None
        self._rng = np.random.default_rng()
        # Florian suggests tracking the sign of Nc between steps.
        self._Nc_sign = +1.0  # assume positive initially

        self.screen = None
        self.fig = None
        self.ax = None

    # ---------- Core API ----------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        theta = self._rng.uniform(-self.init_angle_range, self.init_angle_range)
        thetadot = self._rng.uniform(-self.init_vel_range, self.init_vel_range)
        x = self._rng.uniform(-0.05, 0.05)
        xdot = self._rng.uniform(-self.init_vel_range, self.init_vel_range)

        self.state = np.array([x, xdot, theta, thetadot], dtype=np.float64)
        self._Nc_sign = +1.0  # reasonable default at episode start

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action: Union[int, float, ArrayLike]):
        assert self.state is not None, "Call reset() before step()."

        # Map action to force
        if self.action_type == "discrete":
            assert isinstance(action, (int, np.integer))
            F = -self.force_mag if action == 0 else self.force_mag
        else:
            a = float(np.array(action).squeeze())
            F = float(np.clip(a, -self.force_mag, self.force_mag))

        # Integrate dynamics
        x, xdot, th, thdot = self.state
        if self.integrator == "euler":
            xdd, thdd, Nc, used_sign = self._accelerations(x, xdot, th, thdot, F)
            x_new = x + self.dt * xdot
            xdot_new = xdot + self.dt * xdd
            th_new = self._wrap_angle(th + self.dt * thdot)
            thdot_new = thdot + self.dt * thdd
        else:  # RK4 on the first-order system s' = f(s)
            def f(s):
                xi, xidot, thi, thidot = s
                xi_dd, thi_dd, _, _ = self._accelerations(xi, xidot, thi, thidot, F)
                return np.array([xidot, xi_dd, thidot, thi_dd], dtype=np.float64)

            s = self.state.copy()
            k1 = f(s)
            k2 = f(s + 0.5 * self.dt * k1)
            k3 = f(s + 0.5 * self.dt * k2)
            k4 = f(s + self.dt * k3)
            s_new = s + (self.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            x_new, xdot_new, th_new, thdot_new = s_new
            th_new = self._wrap_angle(th_new)
            # recompute diagnostics at end for info
            xdd, thdd, Nc, used_sign = self._accelerations(x_new, xdot_new, th_new, thdot_new, F)

        self.state = np.array([x_new, xdot_new, th_new, thdot_new], dtype=np.float64)
        self._Nc_sign = used_sign if used_sign != 0 else self._Nc_sign  # track the sign we settled on

        # Termination (classic)
        terminated = bool(
            (x_new < -self.x_threshold)
            or (x_new > self.x_threshold)
            or (th_new < -self.theta_threshold_radians)
            or (th_new > self.theta_threshold_radians)
        )

        if terminated:
            reward = self.termination_penalty
        else:
            reward = 1 - np.abs(np.clip(self.state[2], -self.theta_threshold_radians, self.theta_threshold_radians)) / self.theta_threshold_radians
        info = {
            "x_dd": float(xdd),
            "theta_dd": float(thdd),
            "Nc": float(Nc),
            "Nc_sign_used": float(used_sign),
            "F": float(F),
        }

        if False:#self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, False, info

    # ---------- Dynamics (Florian 2005/2007) ----------

    def _accelerations(
        self, x: float, xdot: float, th: float, thdot: float, F: float
    ) -> Tuple[float, float, float, float]:
        """
        Compute x_dd and theta_dd from Eqs. (20)–(22) (or (23)–(24) when mu_c=mu_p=0).
        Returns (x_dd, theta_dd, Nc, Nc_sign_used).
        """
        mc, mp, l, g = self.mc, self.mp, self.l, self.g
        mu_c, mu_p = self.mu_c, self.mu_p

        if (mu_c == 0.0) and (mu_p == 0.0):
            # Frictionless special case: Eq. (23)-(24)
            # theta_dd = [g sinθ + cosθ * ( -F - mp l θdot^2 sinθ )/(mc+mp)] / [ l * (4/3 - mp cos^2θ /(mc+mp)) ]
            den = l * (4.0 / 3.0 - (mp * (math.cos(th) ** 2)) / (mc + mp))
            num = g * math.sin(th) + math.cos(th) * (
                (-F - mp * l * (thdot ** 2) * math.sin(th)) / (mc + mp)
            )
            theta_dd = num / den

            # x_dd = [ F + mp l ( θdot^2 sinθ - theta_dd cosθ ) ] / (mc+mp)
            x_dd = (F + mp * l * ((thdot ** 2) * math.sin(th) - theta_dd * math.cos(th))) / (mc + mp)

            # For diagnostics: Nc from Eq. (20) with mu=0 (sign typically +)
            Nc = (mc + mp) * g - mp * l * (theta_dd * math.sin(th) + (thdot ** 2) * math.cos(th))
            return x_dd, theta_dd, Nc, _sign(Nc)

        # With friction: Eqs. (20)–(22).
        # Follow Florian's simulation advice (text after Eq. (22)):
        # - Assume Nc sign same as previous step, compute θ¨ via Eq. (21)
        # - Compute Nc via Eq. (20); if sign changed, recompute θ¨ with the new sign
        # - Finally compute x¨ via Eq. (22)
        sNc_guess = self._Nc_sign  # +1 or -1
        theta_dd = self._theta_dd_with_sign(th, thdot, xdot, F, sNc_guess)
        Nc = (mc + mp) * g - mp * l * (theta_dd * math.sin(th) + (thdot ** 2) * math.cos(th))
        sNc = _sign(Nc)
        if sNc != 0.0 and sNc != sNc_guess:
            # Recompute with corrected sign
            theta_dd = self._theta_dd_with_sign(th, thdot, xdot, F, sNc)
            Nc = (mc + mp) * g - mp * l * (theta_dd * math.sin(th) + (thdot ** 2) * math.cos(th))

        sNcX = _sign(Nc * xdot)
        # x¨ = [ F + mp l (θdot^2 sinθ - θ¨ cosθ) - mu_c Nc sgn(Nc xdot) ] / (mc + mp)
        x_dd = (
            F
            + mp * l * ((thdot ** 2) * math.sin(th) - theta_dd * math.cos(th))
            - mu_c * Nc * sNcX
        ) / (mc + mp)

        return x_dd, theta_dd, Nc, (sNc if sNc != 0.0 else sNc_guess)

    def _theta_dd_with_sign(self, th, thdot, xdot, F, sNc: float) -> float:
        """Eq. (21): θ¨ with a given sign(Nc)."""
        mc, mp, l, g = self.mc, self.mp, self.l, self.g
        mu_c, mu_p = self.mu_c, self.mu_p

        sNcX = _sign(sNc * xdot)  # sgn(Nc * xdot) using guessed/updated sign

        # Numerator:
        # g sinθ + cosθ * [ (-F - mp l θdot^2 [sinθ + mu_c sgn(Nc xdot) cosθ])/(mc+mp) + mu_c g sgn(Nc xdot) ]  -  (mu_p θdot)/(mp l)
        num = (
            g * math.sin(th)
            + math.cos(th)
            * (
                (-F - mp * l * (thdot ** 2) * (math.sin(th) + mu_c * sNcX * math.cos(th))) / (mc + mp)
                + mu_c * g * sNcX
            )
            - (mu_p * thdot) / (mp * l)
        )

        # Denominator:
        # l * { 4/3 - [ mp cosθ/(mc+mp) ] * [ cosθ - mu_c sgn(Nc xdot) ] }
        den = l * (4.0 / 3.0 - (mp * math.cos(th) / (mc + mp)) * (math.cos(th) - mu_c * sNcX))

        return num / den

    # ---------- Utils ----------

    def _get_obs(self) -> np.ndarray:
        assert self.state is not None
        return self.state.astype(np.float32)

    @staticmethod
    def _wrap_angle(a: float) -> float:
        # Keep theta within [-pi, pi] for numerical sanity
        return ((a + math.pi) % (2.0 * math.pi)) - math.pi

    # ---------- Rendering (minimal Matplotlib) ----------

    def render(self):
        if self.render_mode is None:
            return

        if self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=(6, 2.5))
            self.ax.set_xlim(-2.8, 2.8)
            self.ax.set_ylim(-0.6, 1.2)
            self.ax.set_aspect("equal")
            self.ax.get_yaxis().set_visible(False)
            self.ax.set_title("CartPole (Florian dynamics)")

        self.ax.cla()
        self.ax.set_xlim(-2.8, 2.8)
        self.ax.set_ylim(-0.6, 1.2)
        self.ax.get_yaxis().set_visible(False)

        x, _, th, _ = self.state
        cart_y = 0.0
        cart_w, cart_h = 0.4, 0.2
        # Draw track
        self.ax.axhline(y=cart_y - 0.1, xmin=0, xmax=1, linewidth=2)
        # Draw cart
        cart = plt.Rectangle((x - cart_w / 2, cart_y - cart_h / 2), cart_w, cart_h, fill=True, alpha=0.6)
        self.ax.add_patch(cart)
        # Draw pole
        px = x + self.l * 2 * math.sin(th)  # pole full length = 2l
        py = cart_y + self.l * 2 * math.cos(th)
        self.ax.plot([x, px], [cart_y, py], linewidth=3)
        self.ax.plot(px, py, "o", markersize=6)

        # Thresholds
        self.ax.axvline(self.x_threshold, color="k", linestyle="--", linewidth=1)
        self.ax.axvline(-self.x_threshold, color="k", linestyle="--", linewidth=1)

        self.fig.canvas.draw()
        if self.render_mode == "human":
            plt.pause(0.001)
        elif self.render_mode == "rgb_array":
            # Convert canvas to RGB array
            self.fig.canvas.draw()
            w, h = self.fig.canvas.get_width_height()
            img = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
            img = img.reshape((h, w, 3))
            return img
        
    def render_from_states(
        self,
        states: np.ndarray,
        max_frames: int | None = None,          # replaces your `len`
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
        Render cart-pole states with Matplotlib and save to videos/<fname> (MOV/ProRes).
        - states: [T, 4] with (x, xdot, theta, thetadot)
        - Streams frames directly to disk (no big frame list).
        """
        # Output path (force .mov for QuickTime compatibility)
        os.makedirs("videos", exist_ok=True)
        root, ext = os.path.splitext(fname)
        if ext.lower() != ".mov":
            ext = ".mov"
        out_path = os.path.join("videos", root + ext)

        # Headless-safe Matplotlib
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import imageio.v2 as imageio  # uses ffmpeg under the hood

        states = np.asarray(states.detach().to("cpu"), dtype=np.float64)
        if states.ndim != 2 or states.shape[1] < 3:
            raise ValueError("states must be [T, 4] with columns [x, xdot, theta, thetadot].")

        T = states.shape[0] if max_frames is None else min(max_frames, states.shape[0])
        T = int(T)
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
        ax.set_title("CartPole Trajectory")

        track_y = -0.1
        ax.plot([-xlim, xlim], [track_y, track_y], linewidth=2)
        if show_bounds:
            ax.axvline(x_threshold, linestyle="--", linewidth=1)
            ax.axvline(-x_threshold, linestyle="--", linewidth=1)

        # Dynamic artists
        cart = plt.Rectangle((0, -cart_h/2), cart_w, cart_h, fill=True, alpha=0.6)
        ax.add_patch(cart)
        (pole_line,) = ax.plot([0, 0], [0, 0], linewidth=3)
        (bob_point,) = ax.plot([0], [0], "o", markersize=6)
        time_text = ax.text(0.02, 0.92, "", transform=ax.transAxes, ha="left", va="top") if overlay_text else None

        # Stream frames directly to a QuickTime-friendly MOV (ProRes 422)
        # - codec: prores_ks
        # - profile 3 = ProRes 422 (standard); pixel format yuv422p10le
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
                x, _, th, _ = states[t]

                # Update cart & pole
                cart.set_xy((x - cart_w/2, 0.0 - cart_h/2))
                px = x + 2 * l * math.sin(th)
                py = 0.0 + 2 * l * math.cos(th)
                pole_line.set_data([x, px], [0.0, py])
                bob_point.set_data([px], [py])

                if time_text is not None:
                    time_text.set_text(f"t={t:04d}  x={x:+.2f}  θ={th:+.2f} rad")

                # Rasterize this frame
                fig.canvas.draw()
                w, h = fig.canvas.get_width_height()
                frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)

                writer.append_data(frame)
        finally:
            writer.close()
            plt.close(fig)

        print(f"Saved video to {out_path}")

    def close(self):
        if self.fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self.fig)
            self.fig, self.ax = None, None


# ---------- Registration helper ----------
def register_cartpole_florian(max_episode_steps, id: str = "CartPoleFlorian-v0", **kwargs):
    """
    Register the environment with Gymnasium.
    Example:
        from cartpole_florian_env import register_cartpole_florian
        register_cartpole_florian()
        import gymnasium as gym
        env = gym.make("CartPoleFlorian-v0", render_mode="human")
    """
    if id in gym.envs.registry:
        # Re-register cleanly for notebooks
        del gym.envs.registry[id]

    gym.register(
        id=id,
        entry_point="cartpole_florian_env:CartPoleFlorianEnv",
        kwargs=kwargs,
    )
