from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from .consistency import SegmentMemory, SegmentRecord


if TYPE_CHECKING:
    from .buffer import ReplayBuffer


def extract_expert_blocks(transitions, expert_mask, min_len: int = 1):
    """Return contiguous expert-control blocks plus their source indices."""
    blocks = []
    block_start = None

    for idx, is_expert in enumerate(expert_mask):
        if is_expert:
            if block_start is None:
                block_start = idx
            continue

        if block_start is not None:
            block = transitions[block_start:idx]
            if len(block) >= min_len:
                blocks.append((block_start, block))
            block_start = None

    if block_start is not None:
        block = transitions[block_start:]
        if len(block) >= min_len:
            blocks.append((block_start, block))

    return blocks


def split_episodes(transitions):
    """Split a flat transition list into episode lists using the done flag."""
    episodes = []
    current = []
    for transition in transitions:
        current.append(transition)
        if bool(transition[4]):
            episodes.append(current)
            current = []
    if current:
        episodes.append(current)
    return episodes


def sliding_windows(transitions, *, segment_len: int, stride: int = 1):
    """Return fixed-length sliding windows over one transition sequence."""
    if segment_len <= 0 or len(transitions) < segment_len:
        return []
    return [
        (start_idx, transitions[start_idx:start_idx + segment_len])
        for start_idx in range(0, len(transitions) - segment_len + 1, max(1, stride))
    ]


def build_segment_records(encoder, windows, *, source: str):
    """Encode candidate windows into proposal-style segment records."""
    if not windows:
        return []

    trajectories = []
    window_payloads = []
    for start_idx, window in windows:
        states = np.array([step[0] for step in window], dtype=np.float32)
        actions = np.array([step[1] for step in window], dtype=np.float32)
        rewards = np.array([step[2] for step in window], dtype=np.float32)
        sa_traj = np.concatenate([states, actions], axis=1)
        trajectories.append(torch.tensor(sa_traj, dtype=torch.float32))
        window_payloads.append((start_idx, window, states, actions, rewards))

    embeddings = encoder.encode_segments(trajectories)
    records = []
    for embedding, payload in zip(embeddings, window_payloads):
        start_idx, window, states, actions, rewards = payload
        records.append(
            (
                start_idx,
                window,
                SegmentRecord(
                    embedding=embedding.numpy(),
                    states=states,
                    actions=actions,
                    rewards=rewards,
                    source=source,
                    metadata={"start_idx": start_idx, "length": len(window)},
                ),
            )
        )
    return records


def build_reference_segments(transitions, *, segment_len: int) -> list[torch.Tensor]:
    """Build reference state-action trajectories from flat transitions."""
    reference_segments: list[torch.Tensor] = []
    for episode in split_episodes(transitions):
        for _, block in sliding_windows(episode, segment_len=segment_len):
            states = np.asarray([step[0] for step in block], dtype=np.float32)
            actions = np.asarray([step[1] for step in block], dtype=np.float32)
            reference_segments.append(
                torch.tensor(np.concatenate([states, actions], axis=1), dtype=torch.float32)
            )
    return reference_segments


def build_reference_segments_from_buffer(
    buffer: "ReplayBuffer",
    *,
    segment_len: int,
) -> list[torch.Tensor]:
    """Build reference trajectories directly from a replay buffer."""
    return build_reference_segments(list(buffer.buffer), segment_len=segment_len)


def bootstrap_segment_memory_from_buffer(
    buffer: "ReplayBuffer",
    encoder,
    *,
    segment_len: int,
) -> tuple[SegmentMemory, int]:
    """Encode reference segments and store them in segment memory."""
    transitions = list(buffer.buffer)
    if len(transitions) < segment_len:
        return SegmentMemory(), 0

    windows = []
    for episode in split_episodes(transitions):
        windows.extend(sliding_windows(episode, segment_len=segment_len))

    segment_records = build_segment_records(encoder, windows, source="offline_expert")
    memory = SegmentMemory()
    memory.extend([record for _, _, record in segment_records])
    return memory, len(segment_records)
