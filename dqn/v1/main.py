import sys
import os 
import numpy as np
from snake_game import SnakeGame
from agent import SnakeAgent

BEST_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.pth")


def _setup_plot():
    """Try to create a live matplotlib plot; return (plt, ax) or (None, None)."""
    try:
        import matplotlib.pyplot as plt
        plt.ion()
        _, ax = plt.subplots(figsize=(12, 5))
        return plt, ax
    except Exception:
        return None, None


def train():
    game  = SnakeGame(render=False)   # no pygame window - much faster
    agent = SnakeAgent()

    if os.path.exists(BEST_MODEL_PATH):
        agent.model.load(BEST_MODEL_PATH)
        agent.target_model.load_state_dict(agent.model.state_dict())
        agent.n_games = 10_000   # makes epsilon = 0.05 (nearly greedy)
        print(f"✓ Resumed from checkpoint  (ε = {max(0.05, 0.995**agent.n_games):.4f})")
    else:
        print("No checkpoint found — starting fresh.")

    scores, mean_scores = [], []
    best_score = 0

    plt, ax = _setup_plot()
    live_plot = plt is not None
    if not live_plot:
        print("No display detected — running in headless mode (text output only).")

    print("Training started. Ctrl+C to stop.\n")

    while True:
        board = game.reset()
        agent.n_games += 1

        # ── Episode ──────────────────────────────────────────────────────────
        while True:
            action = agent.get_action(board, game)        # flood-fill safe
            next_board, reward, done = game.step(action)

            agent.remember(board, action, reward, next_board, done)
            agent.train_short_memory(board, action, reward, next_board, done)

            board = next_board
            if done:
                break

        # ── Post-episode bookkeeping ──────────────────────────────────────────
        score = game.score
        agent.train_long_memory()

        if score > best_score:
            best_score = score
            agent.model.save(BEST_MODEL_PATH)

        scores.append(score)
        mean_100 = float(np.mean(scores[-100:]))
        mean_scores.append(mean_100)

        # ── Live plot (every 50 games) ────────────────────────────────────────
        if live_plot and agent.n_games % 50 == 0:
            try:
                ax.clear()
                ax.plot(scores,      color="lightblue", alpha=0.5, linewidth=0.5, label="Score")
                ax.plot(mean_scores, color="blue",      linewidth=2,              label="Mean-100")
                ax.axhline(best_score, color="green", linestyle="--",
                           label=f"Best: {best_score}")
                ax.set_title(
                    f"Snake CNN DQN  |  Game: {agent.n_games}  "
                    f"|  Best: {best_score}  |  Mean-100: {mean_100:.1f}"
                )
                ax.set_xlabel("Game")
                ax.set_ylabel("Score")
                ax.legend()
                plt.pause(0.01)
            except Exception:
                live_plot = False   # give up on plotting if it breaks

        # ── Console log (every 100 games) ─────────────────────────────────────
        if agent.n_games % 1 == 0:
            print(
                f"Game {agent.n_games:5d} | "
                f"Score {score:3d} | "
                f"Mean-100 {mean_100:5.1f} | "
                f"Best {best_score:3d} | "
                f"ε {agent.epsilon:.3f}",
                flush=True    # ← forces it to print immediately
            )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--watch":
        from watch import watch
        watch()
    else:
        train()
