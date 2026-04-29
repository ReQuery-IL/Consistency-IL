import torch              # PyTorch — the deep learning library we use to build and train neural networks
import torch.nn as nn    # nn = "neural network" sub-module; gives us Linear layers, ReLU, Sequential, etc.


class PolicyNet(nn.Module):
    """Single-head deterministic policy: s → a ∈ [-1, 1]."""
    # nn.Module is the base class every PyTorch neural network must inherit from

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        """Initialize a deterministic policy network."""
        # state_dim  : how many numbers describe the world (2 for MountainCar: position + velocity)
        # action_dim : how many numbers we output (1 for MountainCar: force to apply)
        # hidden_dim : width of the middle layers — more neurons = more expressive but slower to train
        super().__init__()  # always required — initialises the parent nn.Module bookkeeping

        self.net = nn.Sequential(              # stack layers in order; input flows left-to-right through each one
            nn.Linear(state_dim, hidden_dim),  # fully-connected layer: takes the raw state, expands it to hidden_dim numbers
            nn.ReLU(),                         # activation: keeps positive values, zeros out negatives (adds non-linearity)
            nn.Linear(hidden_dim, hidden_dim), # second fully-connected layer: hidden → hidden (learns more complex patterns)
            nn.ReLU(),                         # another activation layer
            nn.Linear(hidden_dim, action_dim), # final layer: collapse hidden representation back down to action size
            nn.Tanh(),                         # squash output to [-1, +1] — matches the environment's valid action range
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of states to actions."""
        # PyTorch calls this automatically when you do net(input)
        return self.net(x)  # pass the input through every layer in self.net and return the result


class QNet(nn.Module):
    """Risk critic: Q(s, a) ≈ P(reaching goal | s, a, π).

    Uses a sigmoid output so values naturally lie in [0, 1], matching the
    binary success reward used during training.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        """Initialize a bounded Q-value network."""
        super().__init__()  # standard parent class setup

        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),  # takes state AND action glued together as one big input vector
            nn.ReLU(),                                       # activation function
            nn.Linear(hidden_dim, hidden_dim),               # hidden → hidden layer
            nn.ReLU(),                                       # activation function
            nn.Linear(hidden_dim, 1),                        # collapse everything down to a single number (the Q-value)
            nn.Sigmoid(),                                    # squash to [0, 1] so Q can be read as a probability of success
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Estimate risk-aware values for state-action pairs."""
        x = torch.cat([state, action], dim=-1)  # glue the state and action arrays end-to-end along the last dimension
        return self.net(x)                       # run the combined input through the network and return the Q-value
