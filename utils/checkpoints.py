from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from core.buffer import ReplayBuffer
from core.consistency import ConflictConfig, ConflictDetector, SegmentMemory
from core.contrastive import ContrastiveTrajectoryEncoder
from utils.config import TRAIN_KEYS


if TYPE_CHECKING:
    from core.agent import ThriftyDAgger


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_agent_checkpoint(agent: "ThriftyDAgger") -> dict:
    """Build a checkpoint payload from the current agent state."""
    train_values = getattr(agent, "_train_values", None)
    if not isinstance(train_values, dict):
        raise ValueError("agent is missing required 'train_values' for checkpoint saving")

    checkpoint = {
        "checkpoint_version": 3,
        "train_values": dict(train_values),
        "policy": [member.state_dict() for member in agent.policy.members],
        "policy_optimizers": [optimizer.state_dict() for optimizer in agent.policy.optimizers],
        "q_net": agent.q_net.state_dict(),
        "q_opt": agent.q_opt.state_dict(),
        "tau_n": agent.tau_n,
        "tau_q": agent.tau_q,
        "switch_back_thresh": agent.switch_back_thresh,
        "history": agent.history,
        "budget": agent.budget,
        "gamma": agent.gamma,
        "state_dim": agent.state_dim,
        "action_dim": agent.action_dim,
        "n_ensemble": len(agent.policy.members),
        "hidden_dim": agent.policy.members[0].net[0].out_features,
        "env": getattr(agent, "_env_id", None),
        "success_threshold": agent.success_threshold,
        "auto_feedback_noise": agent.auto_feedback_noise,
        "buffers": {
            "human": agent.D_human.checkpoint_payload(),
            "robot": agent.D_robot.checkpoint_payload(),
        },
        "segment_memory": agent.segment_memory.checkpoint_payload(),
        "consistency": {
            "config": asdict(agent.conflict_config),
            "use_similarity_filter": agent.use_similarity_filter,
            "use_conflict_filter": agent.use_conflict_filter,
            "use_requery_correction": agent.use_requery_correction,
            "segment_requery_enabled": agent.segment_requery_enabled,
            "consistency_debug": agent.consistency_debug,
        },
        "runtime": {
            "trace_switching": agent.trace_switching,
            "trace_interval": agent.trace_interval,
        },
        "recent_signals": {
            "novelties": list(agent._recent_novelties),
            "q_vals": list(agent._recent_q_vals),
        },
    }
    if agent.encoder is not None:
        checkpoint["encoder"] = agent.encoder.checkpoint_payload()
    return checkpoint


def save_agent_checkpoint(agent: "ThriftyDAgger", path: str | Path) -> Path:
    """Save an agent checkpoint to disk."""
    checkpoint_path = Path(path)
    torch.save(build_agent_checkpoint(agent), checkpoint_path)
    return checkpoint_path


def load_checkpoint(path: str | Path) -> tuple[Path, dict]:
    """Load one raw checkpoint payload and return its resolved path."""
    checkpoint_path = (PROJECT_ROOT / Path(path)).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return checkpoint_path, checkpoint


def get_checkpoint_train_values(checkpoint: dict) -> dict:
    """Return the validated train-value mapping stored in one checkpoint."""
    train_values = checkpoint.get("train_values")
    if not isinstance(train_values, dict):
        raise ValueError("checkpoint is missing required 'train_values' mapping")
    missing = sorted(key for key in TRAIN_KEYS if key not in train_values)
    if missing:
        raise ValueError(
            "checkpoint train_values is missing required keys: " + ", ".join(missing)
        )
    return dict(train_values)


def restore_agent_checkpoint(agent: "ThriftyDAgger", checkpoint: dict) -> None:
    """Restore agent state from checkpoint data."""
    train_values = get_checkpoint_train_values(checkpoint)
    agent._train_values = dict(train_values)

    for member, state_dict in zip(agent.policy.members, checkpoint["policy"]):
        member.load_state_dict(state_dict)
    for optimizer, state_dict in zip(agent.policy.optimizers, checkpoint.get("policy_optimizers", [])):
        optimizer.load_state_dict(state_dict)
    agent.q_net.load_state_dict(checkpoint["q_net"])
    if checkpoint.get("q_opt") is not None:
        agent.q_opt.load_state_dict(checkpoint["q_opt"])
    agent.tau_n = checkpoint["tau_n"]
    agent.tau_q = checkpoint["tau_q"]
    agent.switch_back_thresh = checkpoint["switch_back_thresh"]
    agent.history = checkpoint.get("history", agent.history)
    agent.budget = checkpoint.get("budget", train_values["budget"])
    agent.gamma = checkpoint.get("gamma", train_values["gamma"])
    agent.auto_feedback_noise = checkpoint.get("auto_feedback_noise", train_values["auto_feedback_noise"])
    agent.success_threshold = checkpoint.get("success_threshold", train_values["success_threshold"])

    buffers = checkpoint.get("buffers", {})
    if buffers:
        agent.D_human = ReplayBuffer.from_checkpoint_payload(buffers.get("human"))
        agent.D_robot = ReplayBuffer.from_checkpoint_payload(buffers.get("robot"))

    consistency = checkpoint.get("consistency", {})
    if consistency:
        config_payload = consistency.get("config")
        if config_payload:
            agent.conflict_config = ConflictConfig(**config_payload)
        agent.conflict_detector = ConflictDetector(agent.conflict_config)
        agent.use_similarity_filter = consistency.get("use_similarity_filter", agent.use_similarity_filter)
        agent.use_conflict_filter = consistency.get("use_conflict_filter", agent.use_conflict_filter)
        agent.use_requery_correction = consistency.get("use_requery_correction", agent.use_requery_correction)
        agent.segment_requery_enabled = consistency.get("segment_requery_enabled", agent.segment_requery_enabled)
        agent.consistency_debug = consistency.get("consistency_debug", agent.consistency_debug)

    if "segment_memory" in checkpoint:
        agent.segment_memory = SegmentMemory.from_checkpoint_payload(checkpoint.get("segment_memory"))

    runtime = checkpoint.get("runtime", {})
    agent.trace_switching = runtime.get("trace_switching", agent.trace_switching)
    agent.trace_interval = runtime.get("trace_interval", agent.trace_interval)

    recent = checkpoint.get("recent_signals", {})
    agent._recent_novelties = list(recent.get("novelties", []))
    agent._recent_q_vals = list(recent.get("q_vals", []))

    encoder_payload = checkpoint.get("encoder")
    if encoder_payload is not None:
        agent.encoder = ContrastiveTrajectoryEncoder.from_checkpoint_payload(encoder_payload)

    agent._env_id = train_values["env"]
