import sys
import os
import numpy as np
from snake_game import SnakeGame
from agent import SnakeAgent

HERE        = os.path.dirname(os.path.abspath(__file__))
CKPT_LATEST = os.path.join(HERE, "checkpoint_latest.pth")   # rolling save - resume from here
CKPT_BEST   = os.path.join(HERE, "checkpoint_best.pth")     # best mean-100 - watch mode uses this
OLD_MODEL   = os.path.join(HERE, "best_model.pth")          # v1 file (3-channel) - left untouched

SAVE_LATEST_EVERY = 100   # games
PLOT_EVERY        = 100   # games


def _setup_plot():
    """Try to create a live matplotlib plot; return (plt, ax) or (None, None)."""
    try:
        import matplotlib.pyplot as plt
        plt.ion()
        _, ax = plt.subplots(figsize=(12, 5))
        return plt, ax
    except Exception:
        return None, None


def _meta(agent, best_mean, best_score):
    return {
        "n_games":    int(agent.n_games),
        "env_steps":  int(agent.env_steps),
        "grad_steps": int(agent.grad_steps),
        "best_mean":  float(best_mean),
        "best_score": int(best_score),
    }


def train():
    game  = SnakeGame(render=False)   # no pygame window - much faster
    agent = SnakeAgent()

    best_mean, best_score = 0.0, 0

    # ── Resume ────────────────────────────────────────────────────────────────
    resume_path = next((p for p in (CKPT_LATEST, CKPT_BEST) if os.path.exists(p)),
                       None)
    if resume_path:
        meta = agent.model.load(resume_path)
        agent.target_model.load_state_dict(agent.model.state_dict())
        agent.n_games    = meta.get("n_games", 0)
        agent.env_steps  = meta.get("env_steps", 0)
        agent.grad_steps = meta.get("grad_steps", 0)
        best_mean        = meta.get("best_mean", 0.0)
        best_score       = meta.get("best_score", 0)
        print(f"✓ Resumed from {resume_path}  "
              f"(games={agent.n_games}, best mean-100={best_mean:.1f}, "
              f"best={best_score}, ε={agent.epsilon:.3f})")
    else:
        if os.path.exists(OLD_MODEL):
            print(f"Note: {OLD_MODEL} is from the old 3-channel architecture "
                  f"and can't be loaded — starting fresh (file left untouched).")
        print("No checkpoint found — starting fresh.")

    scores, mean_scores = [], []

    plt, ax = _setup_plot()
    live_plot = plt is not None
    if not live_plot:
        print("No display detected — running in headless mode (text output only).")

    print("Training started. Ctrl+C to stop (progress is saved).\n")

    try:
        while True:
            board = game.reset()
            agent.n_games += 1

            # ── Episode ───────────────────────────────────────────────────────
            while True:
                action = agent.get_action(board, game)        # flood-fill safe
                next_board, reward, done = game.step(action)

                # Mask of immediately-fatal actions in the NEW state - the
                # trainer uses it to keep ungrounded Q-values out of targets.
                next_invalid = (game.invalid_action_mask() if not done
                                else np.zeros(3, dtype=bool))

                agent.remember(board, action, reward, next_board, done,
                               next_invalid)
                agent.maybe_train()   # 128-batch PER update every 4 steps

                board = next_board
                if done:
                    break

            # ── Post-episode bookkeeping ──────────────────────────────────────
            score = game.score
            best_score = max(best_score, score)

            scores.append(score)
            mean_100 = float(np.mean(scores[-100:]))
            mean_scores.append(mean_100)

            # Best checkpoint = best mean-100 over ≥100 fresh games.
            # (Single-game bests are mostly luck; mean-100 measures the policy.
            #  best_mean persists across resumes, so a resumed run can never
            #  overwrite a stronger checkpoint with a weaker one.)
            if len(scores) >= 100 and mean_100 > best_mean:
                best_mean = mean_100
                agent.model.save(CKPT_BEST, meta=_meta(agent, best_mean, best_score))
                print(f"  ★ New best mean-100: {best_mean:.1f} — saved {CKPT_BEST}")

            if agent.n_games % SAVE_LATEST_EVERY == 0:
                agent.model.save(CKPT_LATEST, meta=_meta(agent, best_mean, best_score))

            # ── Live plot ─────────────────────────────────────────────────────
            if live_plot and agent.n_games % PLOT_EVERY == 0:
                try:
                    ax.clear()
                    ax.plot(scores,      color="lightblue", alpha=0.5,
                            linewidth=0.5, label="Score")
                    ax.plot(mean_scores, color="blue", linewidth=2,
                            label="Mean-100")
                    ax.axhline(best_mean, color="green", linestyle="--",
                               label=f"Best mean-100: {best_mean:.1f}")
                    ax.set_title(
                        f"Snake CNN DQN v2  |  Game: {agent.n_games}  "
                        f"|  Best mean-100: {best_mean:.1f}  |  Best: {best_score}"
                    )
                    ax.set_xlabel("Game")
                    ax.set_ylabel("Score")
                    ax.legend()
                    plt.pause(0.01)
                except Exception:
                    live_plot = False   # give up on plotting if it breaks

            # ── Console log (every game) ──────────────────────────────────────
            print(
                f"Game {agent.n_games:5d} | "
                f"Score {score:3d} | "
                f"Mean-100 {mean_100:5.1f} | "
                f"Best mean {best_mean:5.1f} | "
                f"Best {best_score:3d} | "
                f"ε {agent.epsilon:.3f} | "
                f"buf {len(agent.memory):6d}",
                flush=True
            )

    except KeyboardInterrupt:
        agent.model.save(CKPT_LATEST, meta=_meta(agent, best_mean, best_score))
        print(f"\n✓ Interrupted — progress saved to {CKPT_LATEST} "
              f"(games={agent.n_games}, best mean-100={best_mean:.1f})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--watch":
        from watch import watch
        watch()
    else:
        train()
