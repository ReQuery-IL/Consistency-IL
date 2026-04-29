import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # the standard Python plotting library

from utils.config import METHOD_NAME


def plot_history(
    history: dict,
    budget: float,
    env_id: str,
    save_path: str | Path = "thrifty_dagger_results.png",
    show: bool = False,
):
    """Plot the main training history curves."""
    has_consistency_metrics = any(
        history.get(key)
        for key in (
            "segments_accepted",
            "segments_corrected",
            "segments_relabeled",
            "segments_discarded",
        )
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))  # create a 2-row × 2-column grid of subplots; figure is 12×8 inches
    fig.suptitle(f"{METHOD_NAME} — {env_id}", fontsize=14)  # big title spanning the whole figure

    iters = range(1, len(history["returns"]) + 1)  # x-axis values: iteration numbers starting at 1

    # ── Top-left panel: episode return ────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(iters, history["returns"], color="steelblue")  # draw a line of average reward per iteration
    ax.set_title("Episode Return")   # title for this subplot
    ax.set_xlabel("Iteration")       # label for the horizontal axis
    ax.set_ylabel("Avg return")      # label for the vertical axis
    ax.grid(True, alpha=0.3)         # faint grid lines to make values easier to read

    # ── Top-right panel: human intervention rate vs. budget target ────────────
    ax = axes[0, 1]
    ax.plot(iters, history["intervention_rates"], label="Actual", color="darkorange")        # how often the expert was called each iteration
    ax.axhline(budget, color="red", linestyle="--", label=f"Budget ({budget:.0%})")         # horizontal dashed line at the target fraction
    ax.set_title("Human Intervention Rate")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Fraction of steps")
    ax.set_ylim(-0.05, 1.05)  # fix y-axis from 0% to 100% with a tiny margin on each end
    ax.legend()               # show the legend ("Actual" and "Budget" lines)
    ax.grid(True, alpha=0.3)

    # ── Bottom-left panel: success rate (with expert) vs autonomous ───────────
    ax = axes[1, 0]
    ax.plot(iters, history["success_rates"], color="green", label="With expert")
    auto = history.get("autonomous_success_rates", [])
    valid_iters = [i for i, v in zip(iters, auto) if not math.isnan(v)]
    valid_vals  = [v for v in auto if not math.isnan(v)]
    if valid_vals:  # only plot and add legend entry when eval_per_iter > 0
        ax.plot(valid_iters, valid_vals, color="steelblue", linestyle="--", label="Autonomous (no expert)")
    ax.set_title("Success Rate")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Fraction of episodes")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Bottom-right panel: thresholds or consistency-aware filtering stats ───
    ax = axes[1, 1]
    if has_consistency_metrics:
        ax.plot(iters, history.get("segments_accepted", []), label="Accepted", color="seagreen")
        ax.plot(iters, history.get("segments_corrected", []), label="Corrected", color="goldenrod")
        ax.plot(iters, history.get("segments_relabeled", []), label="Relabeled", color="slateblue")
        ax.plot(iters, history.get("segments_discarded", []), label="Discarded", color="darkorange")
        ax.set_title("Segment Decisions")
        ax.set_ylabel("Segments per iteration")
    else:
        ax.plot(iters, history["tau_n"], label="τ_n (novelty)", color="purple")  # novelty threshold — rises as agent explores familiar states
        ax.plot(iters, history["tau_q"], label="τ_q (risk)",    color="crimson") # risk threshold — shifts as Q-values become more reliable
        ax.set_title("Adaptive Thresholds")
        ax.set_ylabel("Threshold value")
    ax.set_xlabel("Iteration")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Add a compact text summary so proposal metrics are visible even on short runs.
    if has_consistency_metrics:
        total_accepted = sum(history.get("segments_accepted", []))
        total_corrected = sum(history.get("segments_corrected", []))
        total_relabeled = sum(history.get("segments_relabeled", []))
        total_discarded = sum(history.get("segments_discarded", []))
        fig.text(
            0.5,
            0.01,
            f"Segment summary | accepted={total_accepted} corrected={total_corrected} "
            f"relabeled={total_relabeled} discarded={total_discarded}",
            ha="center",
            fontsize=9,
        )

    plt.tight_layout(rect=(0, 0.03 if has_consistency_metrics else 0, 1, 1))  # keep room for the summary text when present
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")     # save the figure as a PNG at 150 dots-per-inch
    print(f"\nPlot saved to {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
