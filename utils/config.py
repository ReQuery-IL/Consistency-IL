from __future__ import annotations
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEMO_OUTPUT_DIR = OUTPUTS_DIR / "demos"
RUN_OUTPUT_DIR = OUTPUTS_DIR / "runs"
METHOD_NAME = "Consistency-IL"

TRAIN_KEYS = {
    "env",
    "budget",
    "n_iter",
    "episodes_per_iter",
    "bootstrap_episodes",
    "demo_mode",
    "feedback_mode",
    "requery_mode",
    "eval_per_iter",
    "final_eval_episodes",
    "final_eval_with_switching",
    "demo_action_noise",
    "auto_feedback_noise",
    "noise_prob",
    "intervention_prob",
    "n_ensemble",
    "hidden_dim",
    "lr",
    "gamma",
    "tau_n_init",
    "tau_q_init",
    "success_threshold",
    "bc_epochs",
    "q_epochs",
    "q_batch_size",
    "encoder_pretrain_epochs",
    "encoder_batch_size",
    "encoder_lr",
    "encoder_temperature",
    "encoder_aug_views",
    "encoder_aug_noise",
    "seed",
    "segment_len",
    "consistency_mode",
    "consistency_debug",
    "trace_switching",
    "trace_interval",
}
# ── Check required keys -──────────────────────────────────────────────────

def check_require_train_values(values: dict, context: str) -> None:
    """Require one complete train-value mapping and fail on missing keys."""
    missing = sorted(key for key in TRAIN_KEYS if key not in values)
    if missing:
        raise ValueError(f"missing required train settings in {context}: {', '.join(missing)}")

# ── Get path --───────────────────────────────────────────-----------------
## Time stamp 
def timestamp_string() -> str:
    """Return the current timestamp string used in output paths."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def timestamped_path(path: str | Path) -> Path:
    """Append a fresh timestamp to an output path."""
    output_path = Path(path)
    suffix = output_path.suffix
    stamp = timestamp_string()
    return output_path.with_name(f"{output_path.stem}_{stamp}{suffix}")

## Convert \ to _
def get_env_path_name(env_id: str) -> str:
    """Return one filesystem-safe name for an environment."""
    return env_id.replace("/", "_").replace("-", "_")

## For training outputs
def get_run_dir(env_id: str, stamp: str) -> Path:
    """Return the default run directory for one environment and timestamp."""
    return RUN_OUTPUT_DIR / get_env_path_name(env_id) / stamp

def get_run_checkpoint_path(env_id: str, stamp: str) -> Path:
    """Return the default checkpoint path inside a run directory."""
    return get_run_dir(env_id, stamp) / "checkpoint.pt"

def get_run_params_path(env_id: str, stamp: str) -> Path:
    """Return the resolved params snapshot path inside a run directory."""
    return get_run_dir(env_id, stamp) / "params_used.json"

def get_run_summary_path(env_id: str, stamp: str) -> Path:
    """Return the summary JSON path inside a run directory."""
    return get_run_dir(env_id, stamp) / "summary.json"

def get_run_training_plot_path(env_id: str, stamp: str) -> Path:
    """Return the training plot path inside a run directory."""
    return get_run_dir(env_id, stamp) / "training.png"

## For collect_*_demos.py
def get_human_demo_path(env_id: str) -> Path:
    """Return the default human demo path for an environment."""
    return timestamped_path(DEMO_OUTPUT_DIR / get_env_path_name(env_id) / "human_demo.pt")

def get_expert_demo_path(env_id: str) -> Path:
    """Return the default expert demo path for an environment."""
    return timestamped_path(DEMO_OUTPUT_DIR / get_env_path_name(env_id) / "expert_demo.pt")
