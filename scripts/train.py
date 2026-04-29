from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.agent import ThriftyDAgger
from utils.checkpoints import (
    load_checkpoint,
    get_checkpoint_train_values,
    restore_agent_checkpoint,
)
from utils.config import (
    get_run_checkpoint_path,
    get_run_dir,
    get_run_params_path,
    get_run_summary_path,
    get_run_training_plot_path,
    METHOD_NAME,
    TRAIN_KEYS,
    timestamp_string,
)
from utils.expert_demos import collect_expert_demos_into_buffer
from utils.human_controls import HumanController, print_controls, prompt_requery_relabel
from utils.human_demos import collect_human_demos_into_buffer, load_human_demos_into_buffer
from utils.interaction import make_requery_prompt_adapter
from core.contrastive import ContrastiveTrajectoryEncoder
from core.contrastive import train_supervised_contrastive
from core.segments import build_reference_segments_from_buffer, bootstrap_segment_memory_from_buffer
from envs import make_env
from utils.device import DEVICE, print_device_info

HUMAN_DEMO_FPS = 6
HUMAN_TAKEOVER_FPS = 8


# ── Runtime configuration ────────────────────────────────────────────────────

def configure_consistency(agent: ThriftyDAgger, mode: str, debug: bool, segment_len: int) -> None:
    """Apply consistency-filter settings to an agent."""
    agent.conflict_config.segment_len = segment_len
    agent.consistency_debug = debug
    if mode == "off":
        agent.use_similarity_filter = False
        agent.use_conflict_filter = False
        agent.use_requery_correction = False
    elif mode == "similarity_only":
        agent.use_similarity_filter = True
        agent.use_conflict_filter = False
        agent.use_requery_correction = False
    else:
        agent.use_similarity_filter = True
        agent.use_conflict_filter = True
        agent.use_requery_correction = True


def make_runtime_controller(args, env) -> HumanController | None:
    """Create the interactive controller only when this run needs one."""
    needs_controller = (
        (args.demo_mode == "human" and args.demo_path is None and args.bootstrap_episodes > 0)
        or args.feedback_mode == "human"
        or args.requery_mode == "human"
    )
    if not needs_controller:
        return None
    return HumanController(args.env, env.action_space)


def configure_runtime_interaction(
    agent: ThriftyDAgger,
    args,
    controller: HumanController | None,
) -> None:
    """Attach runtime-only interaction helpers to the agent."""
    agent.trace_switching = args.trace_switching
    agent.trace_interval = args.trace_interval
    agent.segment_requery_enabled = args.requery_mode != "off"
    agent.requery_ui_enabled = agent.segment_requery_enabled and args.requery_mode == "human"
    agent.human_controller = controller
    raw_requery_prompt = lambda **kwargs: prompt_requery_relabel(
        control_scheme=None,
        controller=controller,
        **kwargs,
    )
    agent.requery_prompt_fn = make_requery_prompt_adapter(
        enabled=agent.requery_ui_enabled,
        prompt_fn=raw_requery_prompt,
        env_id=args.env,
        action_space=agent.env.action_space,
    )
    agent.interactive_expert_fn = None
    if args.feedback_mode == "human":
        if controller is None:
            raise RuntimeError("human takeover requires a rendered environment and active keyboard controller")
        agent.interactive_expert_fn = make_human_takeover_fn(controller, HUMAN_TAKEOVER_FPS)


def make_human_takeover_fn(controller: HumanController, takeover_fps: int):
    """Build the callback used during live human takeover."""
    def _human_takeover_action(*, state, context):
        """Query the human controller for one takeover action."""
        step = int(context.get("step", 0))
        total_reward = float(context.get("total_reward", 0.0))
        novelty = context.get("novelty")
        q_val = context.get("q_val")
        robot_action = context.get("robot_action")
        status_lines = [f"step {step} return={total_reward:.1f}"]
        if novelty is not None and q_val is not None:
            status_lines.append(f"nov={float(novelty):.3f} q={float(q_val):.3f}")
        if robot_action is not None:
            status_lines.append(f"robot={np.asarray(robot_action, dtype=np.float32).round(2).tolist()}")
        if context.get("reason") != "continuing_human_takeover":
            print("\n[human takeover]")
            print("  Control passed to human.")
            print(f"  Step {step} | Return {total_reward:.1f}")
            if robot_action is not None:
                print(f"  Robot action: {np.asarray(robot_action, dtype=np.float32).round(2).tolist()}")
                print(f"  Robot meaning: {controller.describe_action(robot_action)}")
            print("  Keyboard controls:")
            for instruction in controller.instructions:
                print(f"    {instruction}")
            print("  Hold the action keys in the environment window to begin.\n")
            return controller.wait_for_manual_action(
                title="HUMAN TAKEOVER",
                lines=[
                    "Control passed to human",
                    f"Step {step} | Return {total_reward:.1f}",
                    "Press and hold the action keys to start",
                ],
                footer_lines=[f"Keys: {instruction}" for instruction in controller.instructions],
                reference_action=robot_action,
                throttle_fps=takeover_fps,
                state=state,
            )
        return controller.current_action(
            caption="HUMAN TAKEOVER",
            status_lines=status_lines,
            throttle_fps=takeover_fps,
            state=state,
        )

    return _human_takeover_action


# ── Agent construction ────────────────────────────────────────────────────────

def build_agent(
    args,
    env,
    controller: HumanController | None = None,
    state_dim: int | None = None,
    action_dim: int | None = None,
) -> ThriftyDAgger:
    """Construct and configure a ThriftyDAgger agent."""
    expert_fn = env.expert_fn
    agent = ThriftyDAgger(
        env=env,
        expert_fn=expert_fn,
        state_dim=state_dim or env.observation_space.shape[0],
        action_dim=action_dim or env.action_space.shape[0],
        budget=args.budget,
        n_ensemble=args.n_ensemble,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        gamma=args.gamma,
        tau_n_init=args.tau_n_init,
        tau_q_init=args.tau_q_init,
        auto_feedback_noise=args.auto_feedback_noise if args.feedback_mode == "auto_noisy" else 0.0,
        noise_prob=args.noise_prob if args.feedback_mode == "auto_noisy" else 1.0,
        intervention_prob=args.intervention_prob,
        success_threshold=args.success_threshold,
    )
    agent._env_id = args.env
    agent._train_values = {key: getattr(args, key) for key in TRAIN_KEYS}
    configure_consistency(agent, args.consistency_mode, args.consistency_debug, args.segment_len)
    configure_runtime_interaction(agent, args, controller)
    return agent


def build_reference_segments(agent: ThriftyDAgger, segment_len: int) -> list[torch.Tensor]:
    """Build reference segments from the human replay buffer."""
    return build_reference_segments_from_buffer(agent.D_human, segment_len=segment_len)


def build_encoder(agent: ThriftyDAgger, hidden_dim: int) -> ContrastiveTrajectoryEncoder:
    """Construct the trajectory encoder from current agent settings."""
    segment_len = agent.conflict_config.segment_len
    reference_segments = build_reference_segments(agent, segment_len)
    return ContrastiveTrajectoryEncoder(
        input_dim=agent.state_dim + agent.action_dim,
        hidden_dim=max(32, hidden_dim),
        expert_demos=reference_segments,
        proj_dim=min(32, max(16, hidden_dim // 2)),
    )


def pretrain_encoder(agent: ThriftyDAgger, encoder: ContrastiveTrajectoryEncoder, args) -> list[float]:
    """Pretrain the trajectory encoder when enough data exists."""
    if not (agent.use_similarity_filter or agent.use_conflict_filter or agent.use_requery_correction):
        return []

    reference_segments = list(encoder.expert_demos)
    if len(reference_segments) < 2:
        print("Skipping trajectory encoder pretraining: need at least 2 bootstrap segments.")
        return []

    print("Pretraining trajectory encoder via supervised contrastive learning...")
    losses = train_supervised_contrastive(
        encoder,
        reference_segments,
        epochs=args.encoder_pretrain_epochs,
        learning_rate=args.encoder_lr,
        batch_size=args.encoder_batch_size,
        temperature=args.encoder_temperature,
        noise_std=args.encoder_aug_noise,
        num_views=args.encoder_aug_views,
        device=DEVICE,
    )
    if losses:
        print(f"  Encoder pretraining complete. final loss={losses[-1]:.4f}")
    return losses


# ── Console output helpers ────────────────────────────────────────────────────

def print_consistency_rules(agent: ThriftyDAgger) -> None:
    """Print the active consistency filtering rules."""
    if not (agent.use_similarity_filter or agent.use_conflict_filter or agent.use_requery_correction):
        return

    cfg = agent.conflict_config
    print("\nConsistency rules:")
    if agent.use_requery_correction:
        noise_scale = agent.auto_feedback_noise
        noise_threshold = max(noise_scale * 1.0, 0.1) if noise_scale > 0 else 0.3
        print(
            f"  per-step noise: L2(action, clean_expert) > {noise_threshold:.2f} "
            "-> single action correction"
        )
    if agent.use_conflict_filter:
        if agent.segment_requery_enabled:
            action_line = "-> choose current vs similar memory action"
            if not agent.requery_ui_enabled:
                action_line = "-> automatic best similar memory action"
        else:
            action_line = "-> keep original chunk (requery disabled)"
        print(
            f"  segment mismatch: action_gap > {cfg.action_threshold:.2f} and "
            f">= {cfg.min_similar_matches_for_conflict} similar matches "
            f"(similarity >= {cfg.similarity_threshold:.2f}) {action_line}"
        )
        print(
            f"  severe discard: action_gap > {cfg.hard_action_threshold:.2f} or "
            f"reward_gap > {cfg.hard_reward_threshold:.2f} with "
            f">= {cfg.min_severe_matches_for_discard} severe matches"
        )


def print_human_flow(args) -> None:
    """Print the current human-in-the-loop execution plan."""
    if getattr(args, "bc_only", False):
        print("\nMethod: BC baseline (bootstrap demos + BC pretrain only, no online loop)")
        return
    print("\nHuman-in-the-loop flow:")
    if args.demo_path:
        print("  bootstrap demos : loaded from saved human demo file")
    elif args.demo_mode == "auto" and args.bootstrap_episodes > 0:
        demo_label = "heuristic expert"
        if args.demo_action_noise > 0:
            demo_label += f" + noise({args.demo_action_noise:.2f})"
        print(f"  bootstrap demos : {demo_label} x {args.bootstrap_episodes}")
    elif args.demo_mode == "human" and args.bootstrap_episodes > 0:
        print(f"  bootstrap demos : request {args.bootstrap_episodes} human demo episodes")
    else:
        print(f"  bootstrap demos : skipped")
    if args.feedback_mode == "human":
        print("  online takeover : human keyboard control")
    else:
        takeover_label = "heuristic expert"
        if args.feedback_mode == "auto_noisy" and args.auto_feedback_noise > 0:
            takeover_label += f" + noise(std={args.auto_feedback_noise:.2f}, prob={args.noise_prob:.2f})"
        print(f"  online takeover : {takeover_label}")
    print(
        "  requery         : "
        + (
            "disabled"
            if args.requery_mode == "off"
            else (
                "choose current vs similar memory action"
                if args.requery_mode == "human"
                else "automatic best similar memory action"
            )
        )
    )
    print(f"  rendering       : {'on for demos, training, and evaluation' if args.render else 'off'}")


def print_interaction_controls(controller: HumanController, args) -> None:
    """Print the keyboard controls for the current run."""
    print_controls(args.env, controller.mapper)
    if args.demo_mode == "human" and args.demo_path is None and args.bootstrap_episodes > 0:
        print("  TAB : discard current demo episode and restart")
        print("  ESC : stop human demo collection and keep only finished episodes")
    if args.feedback_mode == "human":
        print("  During HUMAN takeover, hold the action keys in the env window.")
    if args.requery_mode == "human":
        print("  During REQUERY, press 1-9 to choose between the current and memory actions.")
        print("  During REQUERY, TAB/BACKSPACE discards the whole block.")
    print("")


def summarize_eval(values: list[float], successes: list[float]) -> tuple[float, float, float]:
    """Return mean, std, and success rate for evaluation outputs."""
    if not values:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values)), float(np.mean(successes))


def _jsonify_for_snapshot(value):
    """Convert runtime values to JSON-safe data."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonify_for_snapshot(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify_for_snapshot(item) for item in value]
    return value


# ── Output management ─────────────────────────────────────────────────────────

def prepare_run_outputs(args, argv: list[str]) -> None:
    """Create the per-run output directory and persist the resolved params."""
    stamp = timestamp_string()
    run_dir = get_run_dir(args.env, stamp)
    run_dir.mkdir(parents=True, exist_ok=True)

    args.run_stamp = stamp
    args.run_dir = run_dir
    args.run_checkpoint_path = get_run_checkpoint_path(args.env, stamp)
    args.run_best_checkpoint_path = run_dir / "best_checkpoint.pt"
    args.run_plot_path = get_run_training_plot_path(args.env, stamp)
    args.run_summary_path = get_run_summary_path(args.env, stamp)
    args.run_params_path = get_run_params_path(args.env, stamp)

    snapshot = {
        "timestamp": stamp,
        "command": ["python", "scripts/train.py", *argv],
        "resolved_args": _jsonify_for_snapshot(vars(args)),
    }
    with args.run_params_path.open("w") as f:
        json.dump(snapshot, f, indent=2)

    print(f"Run outputs will be written to {run_dir}")


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args(argv: list[str] | None = None):
    """Parse the minimal train CLI and load all settings from files."""
    argv = list(sys.argv[1:] if argv is None else argv)

    parser = argparse.ArgumentParser(
        description=f"Train the human-in-the-loop {METHOD_NAME} pipeline",
        formatter_class=argparse.HelpFormatter,
    )
    # for retraining with checkpoint
    parser.add_argument("--load", type=str, default=None, help=argparse.SUPPRESS)
    # for training with params
    parser.add_argument("--env", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--demo_path", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no_render", action="store_true", default=False, help=argparse.SUPPRESS)
    parser.add_argument("--no_plot", action="store_true", default=False, help=argparse.SUPPRESS)
    parser.add_argument("--bc_only", action="store_true", default=False, help=argparse.SUPPRESS)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    # mutually exclusive
    if args.load and args.env:
        raise ValueError("pass only one of --load or --env")
    if not args.load and not args.env:
        raise ValueError("pass one of --load or --env")
    if args.load and args.demo_path:
        raise ValueError("--demo_path can only be used with --env")

    # load args
    if args.load:
        # from checkpoint
        checkpoint_path, args.checkpoint = load_checkpoint(args.load)
        args.load = str(checkpoint_path)
        checkpoint_values = get_checkpoint_train_values(args.checkpoint)
        preview_env = make_env(checkpoint_values["env"])
        try:
            values = dict(preview_env.train_values)
        finally:
            preview_env.close()
        values.update(checkpoint_values)
    else:
        # from params
        args.checkpoint = None
        preview_env = make_env(args.env)
        try:
            values = dict(preview_env.train_values)
        finally:
            preview_env.close()
    # all args except run_*
    for key, value in values.items():
        setattr(args, key, value)

    for kv in args.set:
        if "=" not in kv:
            raise ValueError(f"--set requires KEY=VALUE format, got: {kv!r}")
        key, raw = kv.split("=", 1)
        for cast in (int, float):
            try:
                raw = cast(raw); break
            except ValueError:
                pass
        if raw == "true":
            raw = True
        elif raw == "false":
            raw = False
        setattr(args, key, raw)

    if args.bc_only:
        args.consistency_mode = "off"

    human_input_required = (
        (args.demo_mode == "human" and args.demo_path is None and args.bootstrap_episodes > 0)
        or args.feedback_mode == "human"
        or args.requery_mode == "human"
    )
    if args.no_render and human_input_required:
        raise ValueError("--no_render cannot be used when human demo, takeover, or requery input is required.")
    args.render = not args.no_render

    return args


# ── Result persistence ────────────────────────────────────────────────────────

def make_best_checkpoint_saver(agent: ThriftyDAgger, args):
    """Save a checkpoint when autonomous success improves."""
    previous_rates = [
        float(rate)
        for rate in agent.history.get("autonomous_success_rates", [])
        if not np.isnan(rate)
    ]
    best_autonomous_success = max(previous_rates, default=float("-inf"))

    def _save_if_best(**metrics) -> None:
        nonlocal best_autonomous_success
        auto_rate = float(metrics["autonomous_success_rate"])
        if np.isnan(auto_rate) or auto_rate <= best_autonomous_success:
            return
        best_autonomous_success = auto_rate
        agent.save(str(args.run_best_checkpoint_path))

    return _save_if_best


def resolve_method_labels(args) -> tuple[str, str]:
    """Return broad method family and ablation-specific variant label."""
    if getattr(args, "bc_only", False):
        return "BC", "BC"
    if args.consistency_mode == "off":
        return "ThriftyDAgger", "ThriftyDAgger"
    if args.consistency_mode == "similarity_only":
        return "Consistency-IL", "Consistency-IL_similarity_only"
    if args.consistency_mode == "full" and args.requery_mode == "off":
        return "Consistency-IL", "Consistency-IL_no_requery"
    if args.consistency_mode == "full":
        return "Consistency-IL", "Consistency-IL_full"
    return "Consistency-IL", f"Consistency-IL_{args.consistency_mode}"


def save_results(args, history: dict, autonomous_eval, switching_eval=None) -> None:
    """Save summary metrics for a training run."""
    run_summary_path = args.run_summary_path

    method, method_variant = resolve_method_labels(args)
    auto_mean, auto_std, auto_success = autonomous_eval
    if switching_eval is None:
        switch_mean = switch_std = switch_success = None
        evaluation_mode = "autonomous_only"
    else:
        switch_mean, switch_std, switch_success = switching_eval
        evaluation_mode = "autonomous_and_switching"

    results = {
        "env": args.env,
        "method": method,
        "method_variant": method_variant,
        "consistency_mode": args.consistency_mode,
        "requery_mode": args.requery_mode,
        "auto_feedback_noise": args.auto_feedback_noise if args.feedback_mode == "auto_noisy" else 0.0,
        "budget": args.budget,
        "seed": args.seed,
        "evaluation_mode": evaluation_mode,
        "demo_action_noise": args.demo_action_noise,
        "bootstrap_episodes": args.bootstrap_episodes,
        "autonomous_return_mean": auto_mean,
        "autonomous_return_std": auto_std,
        "autonomous_success_rate": auto_success,
        "switching_return_mean": switch_mean,
        "switching_return_std": switch_std,
        "switching_success_rate": switch_success,
        "total_expert_steps": int(sum(history.get("expert_steps", []))),
        "final_conflicts_detected": history.get("conflicts_detected", [0])[-1] if history.get("conflicts_detected") else 0,
        "final_segments_accepted": history.get("segments_accepted", [0])[-1] if history.get("segments_accepted") else 0,
        "final_segments_corrected": history.get("segments_corrected", [0])[-1] if history.get("segments_corrected") else 0,
        "final_segments_relabeled": history.get("segments_relabeled", [0])[-1] if history.get("segments_relabeled") else 0,
        "final_segments_discarded": history.get("segments_discarded", [0])[-1] if history.get("segments_discarded") else 0,
        "history": history,
    }

    with run_summary_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote run summary to {run_summary_path}")


# ── Training entry points ─────────────────────────────────────────────────────

def run_training(args):
    """Build a fresh agent and run the full training pipeline."""
    # Make env
    env = make_env(args.env, render_mode="human" if args.render else None)
    # Make controller
    controller = make_runtime_controller(args, env)
    # Build agent
    agent = build_agent(args, env, controller=controller)

    print_consistency_rules(agent)
    print_human_flow(args)
    if controller is not None:
        print_interaction_controls(controller, args)

    # CASE 1: load demos
    if args.demo_path:
        load_summary = load_human_demos_into_buffer(
            agent.D_human,
            [args.demo_path],
            expected_env=args.env,
        )
        loaded_names = ", ".join(path.name for path in load_summary["files"])
        print(
            "Loaded human demos: "
            f"{load_summary['episodes']} episodes | "
            f"{load_summary['transitions']} transitions | "
            f"{loaded_names}"
        )
    # CASE 2: online human demos
    elif args.demo_mode == "human" and args.bootstrap_episodes > 0:
        print(f"\nCollecting {args.bootstrap_episodes} human bootstrap demo episodes...")
        summary = collect_human_demos_into_buffer(
            agent.D_human,
            env,
            env_id=args.env,
            n_episodes=args.bootstrap_episodes,
            control_scheme=None,
            fps=HUMAN_DEMO_FPS,
            controller=controller,
        )
        if summary["episodes"] == 0:
            raise RuntimeError("no finished human demo episodes were collected")
        print(
            f"Loaded live human demos: {summary['episodes']} episodes | "
            f"{summary['transitions_count']} transitions"
        )
    # CASE 3: online expert demos
    elif args.demo_mode == "auto" and args.bootstrap_episodes > 0:
        summary = collect_expert_demos_into_buffer(
            agent.D_human,
            env,
            expert_fn=env.expert_fn,
            n_episodes=args.bootstrap_episodes,
            success_threshold=args.success_threshold,
            action_noise=args.demo_action_noise,
        )
        print(
            f"Loaded expert demos: {summary['episodes']} episodes | "
            f"{summary['transitions_count']} transitions | "
            f"success {summary['successes']}/{summary['episodes']}"
        )

    # BC-only baseline: skip encoder, segment memory, and online training loop
    if getattr(args, "bc_only", False):
        print("\n[BC baseline] Skipping encoder and online training — BC only.")
        agent.pretrain(
            bc_epochs=args.bc_epochs,
            q_batch_size=args.q_batch_size,
        )
        return env, agent, agent.history

    # Build & train LSTM Encoder
    encoder = build_encoder(agent, args.hidden_dim)
    encoder_losses = pretrain_encoder(agent, encoder, args)
    agent.history["encoder_pretrain_losses"] = encoder_losses
    agent.encoder = encoder

    # Convert demos to segments
    if agent.use_similarity_filter or agent.use_conflict_filter:
        segment_memory, count = bootstrap_segment_memory_from_buffer(
            agent.D_human,
            encoder,
            segment_len=args.segment_len,
        )
        agent.segment_memory = segment_memory
        if count == 0:
            print("  Segment memory bootstrap skipped: not enough expert data.")
        else:
            print(f"  Bootstrapped segment memory with {count} expert segments.")

    # Agent BC train
    agent.pretrain(
        bc_epochs=args.bc_epochs,
        q_batch_size=args.q_batch_size,
    )
    on_iteration_end = make_best_checkpoint_saver(agent, args)
    # Agent interative train (ThriftyDagger + ours)
    history = agent.train(
        encoder=encoder,
        n_iterations=args.n_iter,
        episodes_per_iter=args.episodes_per_iter,
        bc_epochs=args.bc_epochs,
        q_epochs=args.q_epochs,
        q_batch_size=args.q_batch_size,
        eval_per_iter=args.eval_per_iter,
        on_iteration_end=on_iteration_end,
    )
    return env, agent, history


def run_loaded_agent(args):
    """Load an existing checkpoint and resume training."""
    # Make env
    env = make_env(args.env, render_mode="human" if args.render else None)
    # Make controller
    controller = make_runtime_controller(args, env)
    # Build agent
    agent = build_agent(
        args,
        env,
        controller=controller,
    )
    restore_agent_checkpoint(agent, args.checkpoint)
    configure_runtime_interaction(agent, args, controller)

    print_consistency_rules(agent)
    print_human_flow(args)
    if controller is not None:
        print_interaction_controls(controller, args)

    if agent.encoder is None:
        raise ValueError("checkpoint is missing required encoder for resumed training")

    completed_iterations = len(agent.history.get("returns", []))
    remaining_iterations = max(0, args.n_iter - completed_iterations)
    if remaining_iterations == 0:
        print(f"Resume skipped: checkpoint already has {completed_iterations}/{args.n_iter} iterations.")
        return env, agent, agent.history

    on_iteration_end = make_best_checkpoint_saver(agent, args)
    history = agent.train(
        encoder=agent.encoder,
        n_iterations=remaining_iterations,
        episodes_per_iter=args.episodes_per_iter,
        bc_epochs=args.bc_epochs,
        q_epochs=args.q_epochs,
        q_batch_size=args.q_batch_size,
        eval_per_iter=args.eval_per_iter,
        on_iteration_end=on_iteration_end,
    )
    return env, agent, history


# ── Main entry point ──────────────────────────────────────────────────────────

def main(argv: list[str] | None = None):
    """Entry point for training, loading, and final evaluation."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)

    print_device_info()

    # Set seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # Make output directory
    prepare_run_outputs(args, argv)

    env = None
    agent = None
    try:
        if args.load:
            env, agent, history = run_loaded_agent(args)
        else:
            env, agent, history = run_training(args)
        
        # Final Evaluate
        autonomous_returns, autonomous_successes = agent.evaluate(n_episodes=args.final_eval_episodes)
        autonomous_eval = summarize_eval(autonomous_returns, autonomous_successes)
        switching_eval = None
        if args.final_eval_with_switching:
            switching_returns, switching_successes = agent.evaluate(
                n_episodes=args.final_eval_episodes,
                use_switching=True,
            )
            switching_eval = summarize_eval(switching_returns, switching_successes)
        save_results(args, history, autonomous_eval, switching_eval)
        
        # Create checkpoint
        agent.save(str(args.run_checkpoint_path))

        # Make plot
        if not args.no_plot:
            from utils.plotting import plot_history

            plot_history(
                history,
                budget=args.budget,
                env_id=args.env,
                save_path=args.run_plot_path,
                show=False,
            )

    finally:
        if agent is not None:
            agent.close_visualizers()
        if env is not None:
            env.close()

    return args.run_dir


if __name__ == "__main__":
    main()
