import random                  # Python's built-in random module — used to pick random samples from the buffer
from collections import deque  # deque = double-ended queue; automatically drops the oldest item when it hits its size limit

import numpy as np  # for converting stored tuples to NumPy arrays


class ReplayBuffer:
    def __init__(self, max_size: int = 200_000):
        """Create a fixed-size transition replay buffer."""
        # deque with maxlen automatically discards the oldest entry when a new one is appended past the limit
        # this means we always keep the most recent max_size experiences without manual management
        self.buffer: deque = deque(maxlen=max_size)

    def add(self, state, action, reward, next_state, done):
        """Append one transition to the buffer."""
        # store one complete timestep as a single tuple; the deque handles overflow automatically
        self.buffer.append((state, action, reward, next_state, done))

    def as_numpy(self):
        """Return all stored states and actions as NumPy arrays."""
        # zip(*self.buffer) transposes all stored tuples — giving us one tuple per field
        # we only need states and actions; *_ discards reward, next_state, and done
        s, a, *_ = zip(*self.buffer)

        return np.array(s), np.array(a)  # convert both to NumPy arrays and return them as a pair

    def __len__(self):
        """Return the number of stored transitions."""
        return len(self.buffer)  # lets you call len(buffer) to check how many experiences are stored

    @staticmethod
    def _normalize_transition(transition):
        """Convert a transition to a checkpoint-safe format."""
        state, action, reward, next_state, done = transition
        return (
            np.asarray(state, dtype=np.float32),
            np.asarray(action, dtype=np.float32),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            float(done),
        )

    def checkpoint_payload(self) -> dict:
        """Serialize buffer contents for checkpointing."""
        return {
            "max_size": self.buffer.maxlen,
            "transitions": [self._normalize_transition(item) for item in self.buffer],
        }

    @classmethod
    def from_checkpoint_payload(cls, payload: dict | None) -> "ReplayBuffer":
        """Restore a buffer from checkpoint data."""
        payload = payload or {}
        restored = cls(max_size=int(payload.get("max_size", 200_000)))
        for transition in payload.get("transitions", []):
            restored.add(*cls._normalize_transition(transition))
        return restored
