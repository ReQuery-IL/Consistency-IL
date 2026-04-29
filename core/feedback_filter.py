from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch

from .consistency import ConflictDetector, FeedbackDecision, SegmentMemory, SegmentRecord
from .segments import build_segment_records, extract_expert_blocks


if TYPE_CHECKING:
    from .buffer import ReplayBuffer


@dataclass(slots=True)
class EpisodeFeedbackContext:
    human_buffer: "ReplayBuffer"
    robot_buffer: "ReplayBuffer"
    segment_memory: SegmentMemory
    conflict_detector: ConflictDetector
    clean_expert_action: Callable[[np.ndarray], np.ndarray] | None
    trace_fn: Callable[[str], None]
    prompt_requery_relabel_fn: Callable[..., np.ndarray | None]
    announce_requery_pause_fn: Callable[..., None]
    use_similarity_filter: bool
    use_conflict_filter: bool
    use_requery_correction: bool
    segment_requery_enabled: bool
    requery_ui_enabled: bool
    consistency_debug: bool
    interactive_expert_active: bool
    auto_feedback_noise: float


def _format_conflict_trace(result) -> str:
    """Format a short conflict summary for logs."""
    if result is None:
        return ""
    return (
        f"matches={len(result.matches)} "
        f"act_gap={result.mean_action_gap:.3f} "
        f"rew_gap={result.mean_reward_gap:.3f}"
    )


def _same_action_chunk(left, right, atol: float = 1e-4) -> bool:
    """Return whether two action chunks are effectively the same."""
    left_arr = np.asarray(left, dtype=np.float32)
    right_arr = np.asarray(right, dtype=np.float32)
    return left_arr.shape == right_arr.shape and np.allclose(left_arr, right_arr, atol=atol)


def _build_requery_candidate_chunks(result, max_candidates: int = 3) -> list[dict]:
    """Build unique candidate chunks for the requery UI."""
    if result is None:
        return []
    candidates: list[dict] = []
    for match in sorted(result.matches, key=lambda item: item.similarity, reverse=True):
        actions = np.asarray(match.segment.actions, dtype=np.float32)
        if actions.size == 0:
            continue
        if any(_same_action_chunk(actions, candidate["actions"]) for candidate in candidates):
            continue
        candidates.append(
            {
                "source": match.segment.source,
                "similarity": float(match.similarity),
                "action_gap": float(match.action_gap),
                "reward_gap": float(match.reward_gap),
                "actions": actions.copy(),
            }
        )
        if len(candidates) >= max_candidates:
            break
    return candidates


def _detect_noisy_actions(
    window,
    *,
    clean_expert_action: Callable[[np.ndarray], np.ndarray],
    auto_feedback_noise: float,
) -> list[bool]:
    """Flag actions that differ too much from the clean expert."""
    noise_scale = auto_feedback_noise
    threshold = max(noise_scale * 1.0, 0.1) if noise_scale > 0 else 0.3
    noisy = []
    for state, action, *_ in window:
        clean = clean_expert_action(state)
        gap = float(np.linalg.norm(np.asarray(action, dtype=np.float32) - clean))
        noisy.append(gap > threshold)
    return noisy


def _single_action_correction(
    window,
    noisy_mask: list[bool],
    *,
    clean_expert_action: Callable[[np.ndarray], np.ndarray],
):
    """Replace only noisy actions with clean expert actions."""
    corrected = []
    for (state, action, reward, next_state, done), is_noisy in zip(window, noisy_mask):
        corrected_action = clean_expert_action(state) if is_noisy else np.asarray(action, dtype=np.float32)
        corrected.append((state, corrected_action, reward, next_state, done))
    return corrected


def _chunk_stepwise_gap(left: np.ndarray, right: np.ndarray) -> float:
    """Return the mean per-step L2 gap between two action chunks."""
    if left.shape != right.shape or left.size == 0:
        return float("inf")
    return float(np.mean(np.linalg.norm(left - right, axis=1)))


def _select_action_chunk_from_memory(window, record: SegmentRecord, segment_memory: SegmentMemory, conflict_config):
    """Select a replacement chunk only when nearby memory candidates agree."""
    neighbors = segment_memory.top_k(record, k=max(3, int(getattr(conflict_config, "top_k", 3))))
    if len(neighbors) < 2:
        return None

    window_len = len(window)
    compatible = [
        match for match in neighbors
        if match.segment.actions.shape[0] >= window_len
        and match.similarity >= float(getattr(conflict_config, "similarity_threshold", 0.8))
    ]
    if len(compatible) < 2:
        return None

    best = compatible[0].segment
    best_actions = best.actions[:window_len].astype(np.float32)
    support = 1
    agreement_threshold = max(float(getattr(conflict_config, "action_threshold", 0.4)) * 0.5, 0.1)
    for match in compatible[1:]:
        neighbor_actions = match.segment.actions[:window_len].astype(np.float32)
        if _chunk_stepwise_gap(best_actions, neighbor_actions) <= agreement_threshold:
            support += 1

    if support < 2:
        return None

    corrected = []
    for i, (state, _action, reward, next_state, done) in enumerate(window):
        mem_action = best_actions[i]
        corrected.append((state, mem_action, reward, next_state, done))
    return corrected


def _print_consistency_debug(decision_log: list[dict]) -> None:
    """Print a compact consistency decision summary."""
    print("\nConsistency debug:")
    for entry in decision_log[:10]:
        print(
            "  "
            f"start={entry.get('start_idx', -1):3d} "
            f"decision={entry['decision']:>8s} "
            f"sim={entry.get('similarity', 0.0):.3f} "
            f"near={entry.get('nearest_similarity', 0.0):.3f} "
            f"mean_sim={entry.get('mean_similarity', 0.0):.3f} "
            f"act_gap={entry.get('mean_action_gap', 0.0):.3f} "
            f"rew_gap={entry.get('mean_reward_gap', 0.0):.3f} "
            f"reason={entry.get('reason', '')}"
        )
    if len(decision_log) > 10:
        print(f"  ... {len(decision_log) - 10} more decision logs omitted")


def filter_and_commit_episode_feedback(
    *,
    context: EpisodeFeedbackContext,
    encoder,
    episode_transitions,
    episode_frames,
    expert_mask,
    interventions: int,
    segment_len: int,
    consistency_stats: dict,
) -> int:
    """Filter one episode's feedback and commit accepted transitions."""
    rejected_blocks = set()
    corrected_windows = {}

    if interventions > 0 and sum(expert_mask) >= segment_len:
        expert_blocks = extract_expert_blocks(episode_transitions, expert_mask, min_len=segment_len)
        segment_records = build_segment_records(encoder, expert_blocks, source="interactive_expert")

        if segment_records:
            similarities = [1.0] * len(segment_records)
            if context.use_similarity_filter:
                encoder.eval()
                reference_trajs = [
                    torch.tensor(
                        np.concatenate([record.states, record.actions], axis=1),
                        dtype=torch.float32,
                    )
                    for _, _, record in segment_records
                ]
                similarities = encoder.compare_against_expert(reference_trajs)

            for (start_idx, window, record), similarity in zip(segment_records, similarities):
                block_len = len(window)
                block_frames = episode_frames[start_idx:start_idx + block_len]
                orig_actions = np.array([a for _, a, *_ in window], dtype=np.float32)
                clean_actions = np.array(
                    [context.clean_expert_action(state) for state, *_ in window],
                    dtype=np.float32,
                )
                noisy_gap = np.linalg.norm(orig_actions - clean_actions, axis=-1).tolist()
                viz_neighbors: list[dict] = []
                if len(context.segment_memory) > 0:
                    for match in context.segment_memory.top_k(record, k=min(5, len(context.segment_memory))):
                        viz_neighbors.append(
                            {
                                "similarity": float(match.similarity),
                                "action_gap": float(match.action_gap),
                                "reward_gap": float(match.reward_gap),
                                "source": match.segment.source,
                                "actions": match.segment.actions.tolist(),
                            }
                        )

                if context.use_similarity_filter and float(similarity) < 0.0:
                    rejected_blocks.add((start_idx, block_len))
                    consistency_stats["segments_discarded"] += 1
                    context.trace_fn(
                        f"  block[{start_idx}:{start_idx + block_len}] -> DISCARD "
                        f"(negative similarity={float(similarity):.3f})"
                    )
                    consistency_stats["chunk_viz"].append(
                        {
                            "start_idx": start_idx,
                            "block_len": block_len,
                            "decision": "discard_similarity",
                            "similarity": float(similarity),
                            "nearest_similarity": 0.0,
                            "mean_action_gap": 0.0,
                            "mean_reward_gap": 0.0,
                            "reason": "negative expert-reference similarity",
                            "orig_actions": orig_actions.tolist(),
                            "clean_actions": clean_actions.tolist(),
                            "corrected_actions": None,
                            "noisy_mask": [False] * block_len,
                            "noisy_gap": noisy_gap,
                            "neighbors": viz_neighbors,
                        }
                    )
                    consistency_stats["decision_log"].append(
                        {
                            "start_idx": start_idx,
                            "length": block_len,
                            "decision": "discard_similarity",
                            "similarity": float(similarity),
                            "reason": "negative expert-reference similarity",
                        }
                    )
                    continue

                decision = FeedbackDecision.KEEP
                result = None
                if context.use_conflict_filter:
                    result = context.conflict_detector.evaluate(record, context.segment_memory)
                    if result.has_conflict:
                        consistency_stats["conflicts_detected"] += 1
                    decision = result.decision

                if decision == FeedbackDecision.DISCARD:
                    rejected_blocks.add((start_idx, block_len))
                    consistency_stats["segments_discarded"] += 1
                    conflict_trace = _format_conflict_trace(result)
                    context.trace_fn(
                        f"  block[{start_idx}:{start_idx + block_len}] -> DISCARD "
                        f"(sim={float(similarity):.3f} {conflict_trace})"
                    )
                    consistency_stats["chunk_viz"].append(
                        {
                            "start_idx": start_idx,
                            "block_len": block_len,
                            "decision": decision.value,
                            "similarity": float(similarity),
                            "nearest_similarity": 0.0 if result is None else result.nearest_similarity,
                            "mean_action_gap": 0.0 if result is None else result.mean_action_gap,
                            "mean_reward_gap": 0.0 if result is None else result.mean_reward_gap,
                            "reason": "" if result is None else result.reason,
                            "orig_actions": orig_actions.tolist(),
                            "clean_actions": clean_actions.tolist(),
                            "corrected_actions": None,
                            "noisy_mask": [False] * block_len,
                            "noisy_gap": noisy_gap,
                            "neighbors": viz_neighbors,
                        }
                    )
                    consistency_stats["decision_log"].append(
                        {
                            "start_idx": start_idx,
                            "length": block_len,
                            "decision": decision.value,
                            "similarity": float(similarity),
                            "nearest_similarity": 0.0 if result is None else result.nearest_similarity,
                            "mean_similarity": 0.0 if result is None else result.mean_similarity,
                            "mean_action_gap": 0.0 if result is None else result.mean_action_gap,
                            "mean_reward_gap": 0.0 if result is None else result.mean_reward_gap,
                            "reason": "" if result is None else result.reason,
                        }
                    )
                    continue

                noisy_mask = [False] * block_len
                if context.use_requery_correction and not context.interactive_expert_active:
                    noisy_mask = _detect_noisy_actions(
                        window,
                        clean_expert_action=context.clean_expert_action,
                        auto_feedback_noise=context.auto_feedback_noise,
                    )
                    if any(noisy_mask):
                        proposed_window = _single_action_correction(
                            window,
                            noisy_mask,
                            clean_expert_action=context.clean_expert_action,
                        )
                        corrected_action_array = np.array([a for _, a, *_ in proposed_window], dtype=np.float32)
                        if context.requery_ui_enabled:
                            human_actions = context.prompt_requery_relabel_fn(
                                start_idx=start_idx,
                                block_len=block_len,
                                proposal=FeedbackDecision.CORRECT.value,
                                similarity=float(similarity),
                                reason=f"noisy_steps={sum(noisy_mask)}/{block_len}",
                                original_actions=orig_actions,
                                suggested_actions=corrected_action_array,
                                relabel_mask=noisy_mask,
                                frames=block_frames,
                            )
                            if human_actions is None:
                                rejected_blocks.add((start_idx, block_len))
                                consistency_stats["segments_discarded"] += 1
                                consistency_stats["chunk_viz"].append(
                                    {
                                        "start_idx": start_idx,
                                        "block_len": block_len,
                                        "decision": FeedbackDecision.DISCARD.value,
                                        "similarity": float(similarity),
                                        "nearest_similarity": 0.0 if result is None else result.nearest_similarity,
                                        "mean_action_gap": 0.0 if result is None else result.mean_action_gap,
                                        "mean_reward_gap": 0.0 if result is None else result.mean_reward_gap,
                                        "reason": "user_discard_after_manual_relabel",
                                        "orig_actions": orig_actions.tolist(),
                                        "clean_actions": clean_actions.tolist(),
                                        "corrected_actions": corrected_action_array.tolist(),
                                        "noisy_mask": noisy_mask,
                                        "noisy_gap": noisy_gap,
                                        "neighbors": viz_neighbors,
                                    }
                                )
                                context.trace_fn(
                                    f"  block[{start_idx}:{start_idx + block_len}] -> DISCARD "
                                    f"(user discarded manual relabel, sim={float(similarity):.3f})"
                                )
                                continue
                            corrected_windows[start_idx] = [
                                (state, np.asarray(action, dtype=np.float32), reward, next_state, done)
                                for (state, _old_action, reward, next_state, done), action in zip(window, human_actions)
                            ]
                        else:
                            corrected_windows[start_idx] = proposed_window
                        consistency_stats["segments_corrected"] += 1
                        decision = FeedbackDecision.CORRECT
                        context.trace_fn(
                            f"  block[{start_idx}:{start_idx + block_len}] -> CORRECT "
                            f"(noisy_steps={sum(noisy_mask)}/{block_len}, sim={float(similarity):.3f})"
                        )

                if result is not None and result.has_conflict and not any(noisy_mask):
                    if not context.segment_requery_enabled:
                        decision = FeedbackDecision.KEEP
                        conflict_trace = _format_conflict_trace(result)
                        context.trace_fn(
                            f"  block[{start_idx}:{start_idx + block_len}] -> KEEP "
                            f"(requery disabled, sim={float(similarity):.3f} {conflict_trace})"
                        )
                    else:
                        candidate_chunks = _build_requery_candidate_chunks(result)
                        chunk = _select_action_chunk_from_memory(
                            window,
                            record,
                            context.segment_memory,
                            context.conflict_detector.config,
                        )
                        if chunk is not None or candidate_chunks:
                            chunk_actions = (
                                np.array([a for _, a, *_ in chunk], dtype=np.float32)
                                if chunk is not None
                                else None
                            )
                            if context.requery_ui_enabled:
                                context.announce_requery_pause_fn(
                                    start_idx=start_idx,
                                    block_len=block_len,
                                    similarity=float(similarity),
                                    reason="" if result is None else result.reason,
                                )
                                context.trace_fn(
                                    f"  block[{start_idx}:{start_idx + block_len}] -> REQUERY_WAIT "
                                    f"(waiting for human input)"
                                )
                                human_actions = context.prompt_requery_relabel_fn(
                                    start_idx=start_idx,
                                    block_len=block_len,
                                    proposal=FeedbackDecision.REQUERY.value,
                                    similarity=float(similarity),
                                    reason="" if result is None else result.reason,
                                    original_actions=orig_actions,
                                    suggested_actions=chunk_actions,
                                    relabel_mask=[True] * block_len,
                                    frames=block_frames,
                                    candidate_chunks=candidate_chunks,
                                )
                                if human_actions is None:
                                    rejected_blocks.add((start_idx, block_len))
                                    consistency_stats["segments_discarded"] += 1
                                    consistency_stats["chunk_viz"].append(
                                        {
                                            "start_idx": start_idx,
                                            "block_len": block_len,
                                            "decision": FeedbackDecision.DISCARD.value,
                                            "similarity": float(similarity),
                                            "nearest_similarity": 0.0 if result is None else result.nearest_similarity,
                                            "mean_action_gap": 0.0 if result is None else result.mean_action_gap,
                                            "mean_reward_gap": 0.0 if result is None else result.mean_reward_gap,
                                            "reason": "user_discard_after_manual_requery",
                                            "orig_actions": orig_actions.tolist(),
                                            "clean_actions": clean_actions.tolist(),
                                            "corrected_actions": None if chunk_actions is None else chunk_actions.tolist(),
                                            "noisy_mask": noisy_mask if context.use_requery_correction else [False] * block_len,
                                            "noisy_gap": noisy_gap,
                                            "neighbors": viz_neighbors,
                                        }
                                    )
                                    context.trace_fn(
                                        f"  block[{start_idx}:{start_idx + block_len}] -> DISCARD "
                                        f"(user discarded manual requery, sim={float(similarity):.3f})"
                                    )
                                    continue
                                corrected_windows[start_idx] = [
                                    (state, np.asarray(action, dtype=np.float32), reward, next_state, done)
                                    for (state, _old_action, reward, next_state, done), action in zip(window, human_actions)
                                ]
                            elif chunk is not None:
                                corrected_windows[start_idx] = chunk
                            else:
                                conflict_trace = _format_conflict_trace(result)
                                context.trace_fn(
                                    f"  block[{start_idx}:{start_idx + block_len}] -> KEEP "
                                    f"(no full memory chunk available, sim={float(similarity):.3f} {conflict_trace})"
                                )
                                decision = FeedbackDecision.KEEP
                            if decision != FeedbackDecision.KEEP:
                                consistency_stats["segments_relabeled"] += 1
                                decision = FeedbackDecision.REQUERY
                                conflict_trace = _format_conflict_trace(result)
                                context.trace_fn(
                                    f"  block[{start_idx}:{start_idx + block_len}] -> REQUERY "
                                    f"(sim={float(similarity):.3f} {conflict_trace})"
                                )
                        else:
                            conflict_trace = _format_conflict_trace(result)
                            context.trace_fn(
                                f"  block[{start_idx}:{start_idx + block_len}] -> KEEP "
                                f"(no memory chunk available, sim={float(similarity):.3f} {conflict_trace})"
                            )

                corrected_actions_arr = None
                if start_idx in corrected_windows:
                    corrected_actions_arr = np.array(
                        [a for _, a, *_ in corrected_windows[start_idx]],
                        dtype=np.float32,
                    ).tolist()
                consistency_stats["chunk_viz"].append(
                    {
                        "start_idx": start_idx,
                        "block_len": block_len,
                        "decision": decision.value,
                        "similarity": float(similarity),
                        "nearest_similarity": 0.0 if result is None else result.nearest_similarity,
                        "mean_action_gap": 0.0 if result is None else result.mean_action_gap,
                        "mean_reward_gap": 0.0 if result is None else result.mean_reward_gap,
                        "reason": "" if result is None else result.reason,
                        "orig_actions": orig_actions.tolist(),
                        "clean_actions": clean_actions.tolist(),
                        "corrected_actions": corrected_actions_arr,
                        "noisy_mask": noisy_mask if context.use_requery_correction else [False] * block_len,
                        "noisy_gap": noisy_gap,
                        "neighbors": viz_neighbors,
                    }
                )

                consistency_stats["segments_accepted"] += 1
                if decision == FeedbackDecision.KEEP:
                    trace_reason = ""
                    if result is not None and result.reason:
                        trace_reason = f" | {result.reason}"
                    context.trace_fn(
                        f"  block[{start_idx}:{start_idx + block_len}] -> KEEP "
                        f"(sim={float(similarity):.3f}){trace_reason}"
                    )
                if result is not None and (context.consistency_debug or decision != FeedbackDecision.KEEP):
                    consistency_stats["decision_log"].append(
                        {
                            "start_idx": start_idx,
                            "length": block_len,
                            "decision": decision.value,
                            "similarity": float(similarity),
                            "nearest_similarity": result.nearest_similarity,
                            "mean_similarity": result.mean_similarity,
                            "mean_action_gap": result.mean_action_gap,
                            "mean_reward_gap": result.mean_reward_gap,
                            "reason": result.reason,
                        }
                    )

                stored_window = corrected_windows.get(start_idx, window)
                stored_record = build_segment_records(
                    encoder,
                    [(start_idx, stored_window)],
                    source="clarified_expert" if start_idx in corrected_windows else "accepted_expert",
                )[0][2]
                context.segment_memory.add(stored_record)

    keep_human_indices = {idx for idx, acted in enumerate(expert_mask) if acted}
    for start_idx, block_len in rejected_blocks:
        keep_human_indices.difference_update(range(start_idx, start_idx + block_len))

    for start_idx, corrected_window in corrected_windows.items():
        for offset, transition in enumerate(corrected_window):
            idx = start_idx + offset
            if idx < len(episode_transitions):
                episode_transitions[idx] = transition

    if not keep_human_indices and interventions > 0:
        interventions = 0

    for idx, transition in enumerate(episode_transitions):
        if expert_mask[idx]:
            if idx in keep_human_indices:
                context.human_buffer.add(*transition)
        else:
            context.robot_buffer.add(*transition)

    if context.consistency_debug and consistency_stats["decision_log"]:
        _print_consistency_debug(consistency_stats["decision_log"])

    return interventions
