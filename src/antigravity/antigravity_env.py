"""
antigravity_env.py
==================
Selenium environment wrapper for the Antigravity Dino variant (antigravity.html).

Extends ChromeDinoEnv with 2 additional state dimensions:

  State (10 floats):
    [dist, obs_w, obs_h, obs_type, bird_h, speed, dino_y,
     is_crouching, gravity_dir, time_since_flip_norm]

  gravity_dir        : +1.0 for normal, 0.0 for inverted (maps -1→0 for net)
  time_since_flip_norm: frames since last flip / 300 (capped, normalised)

  Action space (same 3):
    0 = do nothing
    1 = flip gravity    ← replaces "jump"
    2 = crouch

Why a separate env?
  The game HTML has different physics (no jump — only gravity flip) and the
  AI needs to see the extra gravity-direction context to learn effectively.
  The DQNAgent is re-created with state_size=10 but is otherwise identical.
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

from src.env.chrome_env import ChromeDinoEnv


class AntigravityEnv(ChromeDinoEnv):
    """
    Environment wrapper for antigravity.html.

    Drop-in replacement for ChromeDinoEnv — just uses a different HTML file
    and produces a 10-dimensional state vector instead of 8.

    Parameters
    ----------
    html_path       : str  — path to antigravity.html
    headless        : bool
    frames_per_step : int
    """

    STATE_SIZE = 12   # override parent's 10 (base 10 + 2 gravity features)
    N_ACTIONS  = 3    # same 3 actions

    _NORM_FLIP_TIME = 300.0   # normalisation denominator for timeSinceFlip

    def __init__(
        self,
        html_path:       str  = "antigravity.html",
        headless:        bool = False,
        frames_per_step: int  = 4,
    ):
        super().__init__(
            html_path       = html_path,
            headless        = headless,
            frames_per_step = frames_per_step,
        )

    # ──────────────────────────────────────────────────────────────
    # Extended state extraction
    # ──────────────────────────────────────────────────────────────

    def _extract_state(self, gs: dict) -> np.ndarray:
        """
        Build the 10-dim normalised state vector.

        First 8 features are the same as the base game.
        Features 9–10 are antigravity-specific.
        """
        # Delegate the base 8 features to the parent
        base = super()._extract_state(gs)

        # Extra features
        grav_dir  = gs.get("gravityDir", 1)
        # Map: +1 (normal) → 1.0 | -1 (inverted) → 0.0
        grav_norm = 1.0 if grav_dir == 1 else 0.0

        flip_time     = float(gs.get("timeSinceFlip", 0))
        flip_time_norm = min(flip_time / self._NORM_FLIP_TIME, 1.0)

        extended = np.array([grav_norm, flip_time_norm], dtype=np.float32)
        return np.concatenate([base, extended])

    # ──────────────────────────────────────────────────────────────
    # Overridden reward shaping
    # ──────────────────────────────────────────────────────────────

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Same as parent but with an extra shaping bonus for quickly adapting
        after a gravity flip (rewarding survival in the first 60 frames).
        """
        state, reward, done, info = super().step(action)

        if not done:
            # self._last_gs is populated by the parent's step() call above
            since_flip = self._last_gs.get("timeSinceFlip", 999)
            if since_flip < 60:
                reward += 0.05   # small extra survival bonus post-flip

        return state, reward, done, info


# ─── Antigravity Trainer ─────────────────────────────────────────────────────

def train_antigravity(
    html_path:       str  = "antigravity.html",
    n_episodes:      int  = 2000,
    headless:        bool = False,
    frames_per_step: int  = 4,
    resume_from:     Optional[str] = None,
    model_dir:       str  = "models/antigravity",
) -> None:
    """
    Convenience function — trains a DQN agent on the Antigravity game.

    Creates its own DQNAgent (state_size=10) and Trainer-like loop.
    """
    import time, csv, datetime
    from pathlib import Path
    from src.ai.dqn_agent import DQNAgent
    from src.training.plotter import save_graph

    model_dir_path = Path(model_dir)
    model_dir_path.mkdir(parents=True, exist_ok=True)
    (model_dir_path / "checkpoints").mkdir(exist_ok=True)

    agent = DQNAgent(
        state_size=AntigravityEnv.STATE_SIZE,
        n_actions =AntigravityEnv.N_ACTIONS,
    )

    if resume_from and Path(resume_from).exists():
        agent.load(resume_from)
        print(f"[RESUME] {resume_from}")

    env = AntigravityEnv(html_path, headless, frames_per_step)
    all_scores = []
    best_score = 0

    print("\n🌀 ANTIGRAVITY MODE TRAINING")
    print(f"   State size: {AntigravityEnv.STATE_SIZE}  "
          f"(+2 gravity features vs standard)")
    print(f"   Action 1 = FLIP GRAVITY (not jump)\n")

    try:
        for ep in range(agent.episode_count, agent.episode_count + n_episodes):
            state = env.reset()
            done  = False
            total_reward = 0.0

            while not done:
                action = agent.select_action(state, training=True)
                next_state, reward, done, info = env.step(action)
                agent.remember(state, action, reward, next_state, done)
                agent.train_step()
                state = next_state
                total_reward += reward

            agent.decay_epsilon()
            score = env._episode_score
            all_scores.append(score)

            if score > best_score:
                best_score = score
                agent.save(str(model_dir_path / "best_antigravity.pth"))

            if (ep + 1) % 10 == 0:
                avg10 = sum(all_scores[-10:]) / min(10, len(all_scores))
                print(f"  Ep {ep+1:>5}  Score: {score:>5}  Avg10: {avg10:>6.1f}"
                      f"  Best: {best_score:>5}  ε: {agent.epsilon:.4f}")
    except KeyboardInterrupt:
        print("\n[STOPPED]")
    finally:
        env.close()
        agent.save(str(model_dir_path / "final_antigravity.pth"))
        save_graph(all_scores, "graphs/antigravity_performance.png")
        print(f"[DONE] Best score: {best_score}")
