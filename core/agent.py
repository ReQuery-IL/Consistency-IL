import random

import gymnasium as gym  # Gymnasium — the standard RL environment library; gives us MountainCar's step/reset API
import numpy as np       # fast numerical arrays used throughout
import torch             # PyTorch deep learning framework
import torch.nn as nn
import torch.optim as optim  # optimisers that adjust network weights (we use Adam)

from .buffer import ReplayBuffer      # our circular experience memory bank
from .consistency import (
    ConflictConfig,
    ConflictDetector,
    SegmentMemory,
)
from .ensemble import EnsemblePolicy  # the committee of N policy brains
from .feedback_filter import EpisodeFeedbackContext, filter_and_commit_episode_feedback
from .networks import QNet
from utils.checkpoints import save_agent_checkpoint
from utils.config import METHOD_NAME
from utils.device import DEVICE
from utils.interaction import announce_requery_pause, disabled_requery_prompt, noop_close_visualizers
from utils.success import episode_success, extract_success_flag, transition_success_target


class ThriftyDAgger:
    """ThriftyDAgger for a continuous-action environment.

    Parameters
    ----------
    env         : Gymnasium environment (MountainCarContinuous-v0)
    expert_fn   : callable(state) → action
    state_dim   : dimension of observation
    action_dim  : dimension of action
    budget      : target fraction of timesteps controlled by human ∈ (0, 1)
    n_ensemble  : number of policy ensemble members
    hidden_dim  : hidden layer width for all networks
    lr          : Adam learning rate
    gamma       : discount factor for Q-function TD
    tau_n_init  : initial novelty threshold (ensemble action std dev)
    tau_q_init  : initial risk threshold; intervene if Q < τ_q
    """

    def __init__(
        self,
        env: gym.Env,           # the Gymnasium environment the robot lives in
        expert_fn,              # a function: state → action (our stand-in human expert)
        state_dim: int,         # number of values in one observation (2 for MountainCar)
        action_dim: int,        # number of values in one action (1 for MountainCar)
        budget: float = 0.3,        # fraction of steps we are allowed to call the expert (30% by default)
        n_ensemble: int = 5,        # how many policy brains sit on the committee
        hidden_dim: int = 64,       # width of all hidden layers across every network
        lr: float = 1e-3,           # Adam learning rate for all networks
        gamma: float = 0.99,        # discount factor: how much future rewards count vs. immediate ones
        tau_n_init: float = 0.05,   # starting novelty threshold — how much disagreement triggers the expert
        tau_q_init: float = 0.4,    # starting risk threshold — how low Q must drop before triggering the expert
        auto_feedback_noise: float = 0.0,  # std dev of noise added only to heuristic takeover/eval feedback
        noise_prob: float = 1.0,         # probability each expert step gets noise applied (1.0 = always)
        intervention_prob: float = 1.0,  # probability the expert actually intervenes when triggered (1.0 = always)
        success_threshold: float | None = None,  # episode return threshold for success; defaults to > 0 when None
    ):
        """Initialize the controller, buffers, and learning modules."""
        self.env = env              # save the environment so all methods can use it
        self.expert_fn = expert_fn  # save the expert function reference
        self.budget = budget        # save the target intervention fraction
        self.gamma = gamma          # save the discount factor
        self.auto_feedback_noise = auto_feedback_noise
        self.noise_prob = noise_prob
        self.intervention_prob = intervention_prob    # chance expert actually steps in when triggered
        self.success_threshold = success_threshold

        # Switching thresholds — recalculated automatically at the end of each iteration
        self.tau_n = tau_n_init  # novelty: call expert if ensemble std dev > τ_n
        self.tau_q = tau_q_init  # risk:    call expert if Q(s, π(s)) < τ_q

        # Switch-back threshold — set after pretraining from demo discrepancies.
        # Expert stays in control until robot action agrees with expert AND Q is safe.
        self.switch_back_thresh = float("inf")  # initialised to inf so expert always stays until pretrain sets it

        # Running logs that collect signals during the current iteration for threshold adaptation
        self._recent_novelties: list = []  # novelty score recorded at every timestep this iteration
        self._recent_q_vals: list = []     # Q-value recorded at every timestep this iteration

        self.state_dim  = state_dim
        self.action_dim = action_dim

        # Build the ensemble policy: a committee of n_ensemble independent PolicyNet brains
        self.policy = EnsemblePolicy(state_dim, action_dim, n_ensemble, hidden_dim, lr)

        # Build the shared risk critic used for switching decisions.
        self.q_net = QNet(state_dim, action_dim, hidden_dim).to(DEVICE)
        self.q_opt = optim.Adam(self.q_net.parameters(), lr=lr)  # Adam will update QNet's weights each training step

        # Two separate experience banks — expert and robot data are stored apart (as described in the paper)
        self.D_human = ReplayBuffer()  # transitions where the expert was in control
        self.D_robot = ReplayBuffer()  # transitions where the robot was in control
        self.segment_memory = SegmentMemory()
        self.conflict_config = ConflictConfig()
        self.conflict_detector = ConflictDetector(self.conflict_config)
        self.use_similarity_filter = True
        self.use_conflict_filter = True
        self.use_requery_correction = True
        self.segment_requery_enabled = True
        self.consistency_debug = False
        self.trace_switching = False
        self.trace_interval = 0
        self.requery_ui_enabled = False
        self.requery_prompt_fn = disabled_requery_prompt
        self.announce_requery_pause_fn = announce_requery_pause
        self.close_visualizers_fn = noop_close_visualizers
        self.interactive_expert_fn = None
        self.human_controller = None
        self.encoder = None

        # Dictionary that accumulates statistics across iterations so we can plot them later
        self.history: dict = {
            "returns": [],             # total environment reward averaged over episodes per iteration
            "intervention_rates": [],  # fraction of steps the expert took over, per iteration
            "success_rates": [],       # fraction of episodes that reached the goal, per iteration
            "tau_n": [],               # snapshot of the novelty threshold after each iteration
            "tau_q": [],               # snapshot of the risk threshold after each iteration
            "conflicts_detected": [],
            "segments_accepted": [],
            "segments_corrected": [],
            "segments_relabeled": [],
            "segments_discarded": [],
            "expert_steps": [],        # raw expert step count per iteration
        }

    # ── Success helper ────────────────────────────────────────────────────────

    def _is_success(
        self,
        total_reward: float,
        *,
        saw_success_signal: bool = False,
        success_seen: bool = False,
    ) -> bool:
        """Return whether an episode meets the success threshold."""
        return episode_success(
            total_reward,
            saw_success_signal=saw_success_signal,
            success_seen=success_seen,
            success_threshold=self.success_threshold,
        )

    # ── Switching helpers ─────────────────────────────────────────────────────

    def _should_intervene(self, state: np.ndarray):
        """Return (intervene: bool, novelty: float, q_val: float)."""
        # convert the state (a plain NumPy array) to a PyTorch tensor with an extra batch dimension → shape [1, state_dim]
        s_t = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)

        mean_action, variance = self.policy.predict(s_t)  # ask all ensemble members; get average action + disagreement score

        novelty = variance.item() ** 0.5  # square root converts variance to standard deviation; higher = more unfamiliar state

        self.q_net.eval()  # switch QNet to evaluation mode (disables training-only behaviour)
        with torch.no_grad():  # don't track gradients — we are just querying, not learning
            q_val = self.q_net(s_t, mean_action).item()  # ask QNet: P(success from here)? .item() converts 1-element tensor → plain float

        # intervene if the state is novel OR risky — either condition alone is enough to call the expert
        return (novelty > self.tau_n or q_val < self.tau_q), novelty, q_val

    def _trace(self, message: str) -> None:
        """Print a trace message when switching traces are enabled."""
        if self.trace_switching:
            print(message)

    def close_visualizers(self) -> None:
        """Close any attached visualization helpers."""
        self.close_visualizers_fn()

    def _adapt_thresholds(self) -> None:
        """Update intervention thresholds from recent rollout signals."""
        if self._recent_novelties:
            self.tau_n = float(np.percentile(self._recent_novelties, (1.0 - self.budget) * 100))

        if self._recent_q_vals:
            self.tau_q = float(np.percentile(self._recent_q_vals, self.budget * 100))

        self.tau_n = float(np.clip(self.tau_n, 1e-3, 5.0))
        self.tau_q = float(np.clip(self.tau_q, 0.01, 0.99))

        self._recent_novelties = []
        self._recent_q_vals = []

    def _train_q(self, *, epochs: int = 50, batch_size: int = 256) -> None:
        """Train the risk critic on the combined human and robot buffers."""
        combined = list(self.D_human.buffer) + list(self.D_robot.buffer)

        if len(combined) < batch_size:
            print(f"  Q: skipped (need >= {batch_size} samples, have {len(combined)})")
            return

        self.q_net.train()
        print(f"  Q: training for {epochs} epochs on {len(combined)} transitions")

        for epoch_idx in range(epochs):
            batch = random.sample(combined, min(batch_size, len(combined)))

            s = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32, device=DEVICE)
            a = torch.tensor(np.array([b[1] for b in batch]), dtype=torch.float32, device=DEVICE)
            r = torch.tensor(np.array([b[2] for b in batch]), dtype=torch.float32, device=DEVICE).unsqueeze(1)
            ns = torch.tensor(np.array([b[3] for b in batch]), dtype=torch.float32, device=DEVICE)
            d = torch.tensor(np.array([b[4] for b in batch]), dtype=torch.float32, device=DEVICE).unsqueeze(1)

            with torch.no_grad():
                next_a, _ = self.policy.predict(ns)
                q_next = self.q_net(ns, next_a)
                target = (r + self.gamma * (1.0 - d) * q_next).clamp(0.0, 1.0)

            loss = nn.MSELoss()(self.q_net(s, a), target)
            self.q_opt.zero_grad()
            loss.backward()
            self.q_opt.step()
            if epoch_idx == 0 or (epoch_idx + 1) % 25 == 0 or epoch_idx + 1 == epochs:
                print(f"    q epoch {epoch_idx + 1}/{epochs} | loss={loss.item():.4f}")

    def _expert_action(self, state: np.ndarray, context: dict | None = None) -> np.ndarray:
        """Call the expert and optionally perturb its action with Gaussian noise."""
        phase = (context or {}).get("phase")
        if self.interactive_expert_fn is not None and phase in {"takeover", "eval_takeover"}:
            action = np.asarray(self.interactive_expert_fn(state=state, context=context or {}), dtype=np.float32)
            return np.clip(action, self.env.action_space.low, self.env.action_space.high).astype(np.float32)

        action = np.asarray(self.expert_fn(state), dtype=np.float32)
        noise_std = 0.0
        if phase in {"takeover", "eval_takeover"} and self.auto_feedback_noise > 0:
            noise_std = self.auto_feedback_noise
        if noise_std > 0 and np.random.random() < self.noise_prob:
            noise = np.random.normal(0, noise_std, size=action.shape)
            action = np.clip(
                action + noise,
                self.env.action_space.low,
                self.env.action_space.high,
            )
        return action.astype(np.float32)

    def _robot_action(self, state: np.ndarray) -> np.ndarray:
        """Return the current policy action for one state."""
        s_t = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        mean_action, _ = self.policy.predict(s_t)    # get the ensemble's average recommended action; ignore variance
        return mean_action.squeeze(0).cpu().numpy()   # remove the batch dimension and convert back to NumPy for the environment

    def _clean_expert_action(self, state: np.ndarray) -> np.ndarray:
        """Return the expert action without injected demonstration noise."""
        action = np.asarray(self.expert_fn(state), dtype=np.float32)
        return np.clip(action, self.env.action_space.low, self.env.action_space.high).astype(np.float32)

    # ── Episode rollout ───────────────────────────────────────────────────────

    def run_episode(self, encoder, k=10, episode_label: str = "train"):
        """One episode with the ThriftyDAgger switching policy.

        Includes a minimum expert takeover duration and a post-episode
        LSTM evaluation to filter out noisy expert demonstrations.

        Returns (total_env_reward, intervention_rate, success, steps).
        """
        state, _ = self.env.reset()
        done = False
        total_reward = 0.0
        interventions = 0
        steps = 0
        success = False
        success_seen = False
        saw_success_signal = False
        expert_mode = False
        prev_expert_mode = False

        # Track the original episode timeline so consistency filtering operates
        # on true contiguous takeover blocks rather than compressed human-only steps.
        episode_transitions = []
        episode_frames = []
        expert_mask = []
        current_expert_duration = 0

        # Define constraints (ensure these exist in your class __init__)
        min_expert_steps = k  # Guarantees at least one pure expert window of size k

        consistency_stats = {
            "conflicts_detected": 0,
            "segments_accepted": 0,
            "segments_corrected": 0,
            "segments_relabeled": 0,
            "segments_discarded": 0,
            "decision_log": [],
            "chunk_viz": [],       # per-chunk data for visualize_chunks.py
            "expert_mask": [],     # full episode expert/robot mask (populated below)
            "episode_rewards": [], # per-step rewards (populated below)
        }


        while not done:
            trigger, novelty, q_val = self._should_intervene(state)
            robot_action = self._robot_action(state)
            expert_action = None
            discrepancy = None

            expert_acted = False
            if expert_mode:
                expert_action = self._expert_action(
                    state,
                    context={
                        "phase": "takeover",
                        "episode_label": episode_label,
                        "step": steps,
                        "total_reward": total_reward,
                        "novelty": novelty,
                        "q_val": q_val,
                        "robot_action": robot_action,
                        "reason": "continuing_human_takeover",
                    },
                )
                discrepancy = float(np.sum((robot_action - expert_action) ** 2))

                current_expert_duration += 1
                can_switch_back = current_expert_duration >= min_expert_steps

                # Switch back only if duration met AND state is safe/actions align
                if can_switch_back and discrepancy < self.switch_back_thresh and q_val > self.tau_q:
                    expert_mode = False
                    current_expert_duration = 0
                    action = robot_action
                else:
                    action = expert_action
                    expert_acted = True
                    interventions += 1
            else:
                if trigger and np.random.random() < self.intervention_prob:
                    expert_mode = True
                    current_expert_duration = 1
                    expert_action = self._expert_action(
                        state,
                        context={
                            "phase": "takeover",
                            "episode_label": episode_label,
                            "step": steps,
                            "total_reward": total_reward,
                            "novelty": novelty,
                            "q_val": q_val,
                            "robot_action": robot_action,
                            "reason": "novelty_or_risk_trigger",
                        },
                    )
                    action = expert_action
                    expert_acted = True
                    interventions += 1
                else:
                    action = robot_action

            if expert_mode != prev_expert_mode:
                if expert_mode:
                    self._trace(
                        f"[step {steps:04d}] ROBOT -> HUMAN | "
                        f"novelty={novelty:.3f} tau_n={self.tau_n:.3f} | "
                        f"q={q_val:.3f} tau_q={self.tau_q:.3f}"
                    )
                else:
                    self._trace(
                        f"[step {steps:04d}] HUMAN -> ROBOT | "
                        f"q={q_val:.3f} tau_q={self.tau_q:.3f}"
                    )
                prev_expert_mode = expert_mode

            # Track full trajectory and who was in control
            expert_mask.append(expert_acted)

            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            success_r = transition_success_target(reward=reward, terminated=terminated, info=info)
            success_flag = extract_success_flag(info)
            if success_flag is not None:
                saw_success_signal = True
                success_seen = success_seen or success_flag

            self._recent_novelties.append(novelty)
            self._recent_q_vals.append(q_val)

            # Store transitions in the original episode timeline.
            transition = (state, action, success_r, next_state, float(done))
            episode_transitions.append(transition)
            if self.human_controller is not None:
                episode_frames.append(self.human_controller.capture_frame())
            else:
                episode_frames.append(None)
            consistency_stats["episode_rewards"].append(float(reward))

            total_reward += reward
            steps += 1
            state = next_state

            if self.trace_interval > 0 and steps % self.trace_interval == 0:
                mode = "HUMAN" if expert_acted else "ROBOT"
                self._trace(
                    f"[step {steps:04d}] mode={mode:<5s} reward={reward:8.2f} "
                    f"return={total_reward:8.2f} novelty={novelty:.3f} q={q_val:.3f}"
                )

        consistency_stats["expert_mask"] = list(expert_mask)
        feedback_context = EpisodeFeedbackContext(
            human_buffer=self.D_human,
            robot_buffer=self.D_robot,
            segment_memory=self.segment_memory,
            conflict_detector=self.conflict_detector,
            clean_expert_action=self._clean_expert_action,
            trace_fn=self._trace,
            prompt_requery_relabel_fn=self.requery_prompt_fn,
            announce_requery_pause_fn=self.announce_requery_pause_fn,
            use_similarity_filter=self.use_similarity_filter,
            use_conflict_filter=self.use_conflict_filter,
            use_requery_correction=self.use_requery_correction,
            segment_requery_enabled=self.segment_requery_enabled,
            requery_ui_enabled=self.requery_ui_enabled,
            consistency_debug=self.consistency_debug,
            interactive_expert_active=self.interactive_expert_fn is not None,
            auto_feedback_noise=self.auto_feedback_noise,
        )
        interventions = filter_and_commit_episode_feedback(
            context=feedback_context,
            encoder=encoder,
            episode_transitions=episode_transitions,
            episode_frames=episode_frames,
            expert_mask=expert_mask,
            interventions=interventions,
            segment_len=k,
            consistency_stats=consistency_stats,
        )

        rate = interventions / steps if steps > 0 else 0.0
        consistency_stats["expert_steps"] = interventions
        success = self._is_success(
            total_reward,
            saw_success_signal=saw_success_signal,
            success_seen=success_seen,
        )
        return total_reward, rate, success, steps, consistency_stats

    # ── Pretraining ───────────────────────────────────────────────────────────

    def pretrain(self, bc_epochs: int = 100, q_epochs: int = 200, q_batch_size: int = 256) -> None:
        """Run the offline pretraining stage."""
        if len(self.D_human) == 0:
            print("Warning: D_human is empty.  Skipping pretraining.")
            return

        print("Pretraining ensemble via behaviour cloning on D_human...")
        states, actions = self.D_human.as_numpy()
        self.policy.train_bc(states, actions, epochs=bc_epochs)

        print("Initialising Q-network on D_human...")
        self._train_q(epochs=q_epochs, batch_size=q_batch_size)

        discrepancies = []
        for entry in self.D_human.buffer:
            state, expert_action = entry[0], entry[1]
            robot_action = self._robot_action(state)
            discrepancies.append(float(np.sum((robot_action - expert_action) ** 2)))
        self.switch_back_thresh = float(np.mean(discrepancies))
        print(f"  Switch-back threshold set to {self.switch_back_thresh:.4f}")

        print("  Pretraining complete.")

    # ── Main training loop ────────────────────────────────────────────────────

    def train(
        self,
        encoder,
        n_iterations: int = 20,       # how many full DAgger rounds to run
        episodes_per_iter: int = 5,   # how many episodes to collect before retraining
        bc_epochs: int = 50,          # how many epochs to retrain the ensemble each round
        q_epochs: int = 50,           # how many epochs to retrain QNet each round
        q_batch_size: int = 256,      # QNet minibatch size
        eval_per_iter: int = 5,       # pure-autonomous test episodes run after each iteration (0 = skip)
        on_iteration_end=None,

    ) -> dict:
        """Run the main iterative training loop."""
        if "autonomous_success_rates" not in self.history:
            self.history["autonomous_success_rates"] = []
        start_iteration = len(self.history["returns"])
        total_iterations = start_iteration + n_iterations
        print(f"\n{'='*60}")
        print(
            f"{METHOD_NAME}  |  budget={self.budget:.0%}  |  "
            f"iters={total_iterations}  |  eps/iter={episodes_per_iter}"
        )
        print(f"{'='*60}")

        for it in range(n_iterations):
            ep_returns, ep_rates, ep_successes = [], [], []
            iter_conflicts = 0
            iter_accepted = 0
            iter_corrected = 0
            iter_relabeled = 0
            iter_discarded = 0
            iter_expert_steps = 0

            for episode_idx in range(episodes_per_iter):
                ret, rate, success, _, consistency_stats = self.run_episode(
                    encoder,
                    episode_label=f"train iter {it + 1} ep {episode_idx + 1}",
                )
                ep_returns.append(ret)
                ep_rates.append(rate)
                ep_successes.append(float(success))
                iter_conflicts += consistency_stats["conflicts_detected"]
                iter_accepted += consistency_stats["segments_accepted"]
                iter_corrected += consistency_stats["segments_corrected"]
                iter_relabeled += consistency_stats["segments_relabeled"]
                iter_discarded += consistency_stats["segments_discarded"]
                iter_expert_steps += consistency_stats["expert_steps"]

            avg_ret = float(np.mean(ep_returns))
            avg_rate = float(np.mean(ep_rates))
            avg_success = float(np.mean(ep_successes))

            if len(self.D_human) > 0:
                states, actions = self.D_human.as_numpy()
                self.policy.train_bc(states, actions, epochs=bc_epochs)

            self._train_q(epochs=q_epochs, batch_size=q_batch_size)
            self._adapt_thresholds()

            self.history["returns"].append(avg_ret)
            self.history["intervention_rates"].append(avg_rate)
            self.history["success_rates"].append(avg_success)
            self.history["tau_n"].append(self.tau_n)
            self.history["tau_q"].append(self.tau_q)
            self.history["conflicts_detected"].append(iter_conflicts)
            self.history["segments_accepted"].append(iter_accepted)
            self.history["segments_corrected"].append(iter_corrected)
            self.history["segments_relabeled"].append(iter_relabeled)
            self.history["segments_discarded"].append(iter_discarded)
            self.history["expert_steps"].append(iter_expert_steps)

            if eval_per_iter > 0:
                _, auto_successes = self.evaluate(n_episodes=eval_per_iter)
                auto_rate = float(np.mean(auto_successes))
            else:
                auto_rate = float("nan")
            self.history["autonomous_success_rates"].append(auto_rate)

            print(
                f"Iter {start_iteration + it + 1:3d}/{total_iterations} | "
                f"Return {avg_ret:8.1f} | "
                f"Human {avg_rate:.0%} (budget {self.budget:.0%}) | "
                f"Success {avg_success:.0%} | "
                f"Solo {auto_rate:.0%} | "
                f"Accept {iter_accepted:3d} | "
                f"Correct {iter_corrected:3d} | "
                f"ReLbl {iter_relabeled:3d} | "
                f"Drop {iter_discarded:3d} | "
                f"τ_n={self.tau_n:.4f} τ_q={self.tau_q:.4f} | "
                f"|D_h|={len(self.D_human)} |D_r|={len(self.D_robot)}"
            )
            if on_iteration_end is not None:
                on_iteration_end(
                    iteration=start_iteration + it + 1,
                    total_iterations=total_iterations,
                    avg_return=avg_ret,
                    intervention_rate=avg_rate,
                    success_rate=avg_success,
                    autonomous_success_rate=auto_rate,
                )

        return self.history

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(
        self,
        n_episodes: int = 20,
        use_switching: bool = False,
    ) -> tuple:
        """Evaluate the current policy with optional expert switching."""
        returns, successes = [], []

        for episode_idx in range(n_episodes):
            state, _ = self.env.reset()
            done = False
            total_reward = 0.0
            steps = 0
            prev_intervene = False
            success_seen = False
            saw_success_signal = False

            while not done:
                robot_action = self._robot_action(state)
                intervene_signal, novelty, q_val = self._should_intervene(state)
                if use_switching:
                    intervene = intervene_signal
                    if intervene:
                        action = self._expert_action(
                            state,
                            context={
                                "phase": "eval_takeover",
                                "episode_index": episode_idx,
                                "step": steps,
                                "total_reward": total_reward,
                                "novelty": novelty,
                                "q_val": q_val,
                                "robot_action": robot_action,
                                "reason": "evaluation_switching_trigger",
                            },
                        )
                    else:
                        action = robot_action
                    if intervene != prev_intervene:
                        if intervene:
                            self._trace(
                                f"[eval step {steps:04d}] ROBOT -> HUMAN | "
                                f"novelty={novelty:.3f} tau_n={self.tau_n:.3f} | "
                                f"q={q_val:.3f} tau_q={self.tau_q:.3f}"
                            )
                        else:
                            self._trace(
                                f"[eval step {steps:04d}] HUMAN -> ROBOT | "
                                f"novelty={novelty:.3f} q={q_val:.3f}"
                            )
                        prev_intervene = intervene
                else:
                    action = robot_action

                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                total_reward += reward
                state = next_state
                steps += 1
                success_flag = extract_success_flag(info)
                if success_flag is not None:
                    saw_success_signal = True
                    success_seen = success_seen or success_flag

                if use_switching and self.trace_interval > 0 and steps % self.trace_interval == 0:
                    mode = "HUMAN" if prev_intervene else "ROBOT"
                    self._trace(
                        f"[eval step {steps:04d}] mode={mode:<5s} reward={reward:8.2f} "
                        f"return={total_reward:8.2f}"
                    )

            returns.append(total_reward)
            episode_success = self._is_success(
                total_reward,
                saw_success_signal=saw_success_signal,
                success_seen=success_seen,
            )
            successes.append(1.0 if episode_success else 0.0)

        mode = "switching" if use_switching else "autonomous"
        print(f"\nEvaluation ({mode}, n={n_episodes}):")
        print(f"  Return : {np.mean(returns):.2f} ± {np.std(returns):.2f}")
        print(f"  Success: {np.mean(successes):.0%}")
        return returns, successes

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save all trained weights and thresholds to *path* (a .pt file)."""
        save_agent_checkpoint(self, path)
        print(f"  Saved model to {path}")
