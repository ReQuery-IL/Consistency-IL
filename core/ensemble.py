import numpy as np              # NumPy — fast numerical arrays used for data preparation
import torch                    # PyTorch — deep learning framework
import torch.nn as nn           # neural network layers and loss functions
import torch.optim as optim     # optimisers (Adam, SGD, etc.) that update network weights

from .networks import PolicyNet  # import our single-brain policy network from networks.py
from utils.device import DEVICE


class EnsemblePolicy:
    """Ensemble of N policy networks.

    Each member is trained on a bootstrap resample of the expert dataset,
    encouraging diversity.  Action variance across members serves as the
    novelty signal: high variance ↔ state is out-of-distribution.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        n_members: int = 5,    # how many independent brains to keep in the committee (default: 5)
        hidden_dim: int = 64,  # width of each brain's hidden layers
        lr: float = 1e-3,      # how fast each brain's weights are updated during training (Adam learning rate)
    ):
        """Initialize ensemble members and their optimizers."""
        # create n_members completely independent PolicyNet instances — each starts with different random weights
        self.members = [PolicyNet(state_dim, action_dim, hidden_dim).to(DEVICE) for _ in range(n_members)]

        # give each brain its own Adam optimiser so their weights update independently of each other
        self.optimizers = [optim.Adam(m.parameters(), lr=lr) for m in self.members]

        self.n_members = n_members  # remember the count for use elsewhere

    def predict(self, state_t: torch.Tensor):
        """Returns (mean_action, per-sample action variance) with no grad."""
        with torch.no_grad():  # don't track gradients — we're just asking for predictions, not training
            # ask every member what action they would take; stack their answers into shape (N_members, batch_size, action_dim)
            actions = torch.stack([m(state_t) for m in self.members])  # (N, B, A)

        mean_action = actions.mean(dim=0)           # average all members' answers → the ensemble's best guess at the right action
        variance = actions.var(dim=0).mean(dim=-1)  # how much the members disagree → the novelty score (high = unfamiliar state)

        return mean_action, variance

    def train_bc(
        self,
        states: np.ndarray,    # all expert states collected so far
        actions: np.ndarray,   # the corresponding expert actions for each state
        epochs: int = 50,      # how many full passes over the data each member makes
        batch_size: int = 256, # how many samples to process at once per gradient update
    ) -> None:
        """Behaviour-cloning update for every ensemble member.

        Each member trains on a bootstrap sample of (states, actions).
        """
        n = len(states)  # total number of training examples available

        print(f"  BC: training {self.n_members} ensemble members for {epochs} epochs on {n} samples")
        for member_idx, (member, optimizer) in enumerate(zip(self.members, self.optimizers), start=1):  # loop over each brain paired with its optimiser
            member.train()  # tell PyTorch we're in training mode (activates features like dropout if used)
            print(f"    member {member_idx}/{self.n_members}...")

            # bootstrap resample: randomly pick n indices WITH replacement
            # → some examples appear multiple times, others are left out
            # → each member sees a slightly different dataset, keeping their opinions diverse
            idx = np.random.choice(n, size=n, replace=True)

            s_all = torch.tensor(states[idx], dtype=torch.float32, device=DEVICE)
            a_all = torch.tensor(actions[idx], dtype=torch.float32, device=DEVICE)

            for _ in range(epochs):  # repeat the full dataset this many times
                perm = torch.randperm(n)  # create a random ordering of all indices to avoid learning spurious patterns

                for start in range(0, n, batch_size):  # step through the data in fixed-size chunks
                    b = perm[start : start + batch_size]  # indices for this mini-batch

                    optimizer.zero_grad()                          # clear any leftover gradients from the previous step
                    loss = nn.MSELoss()(member(s_all[b]), a_all[b])  # mean-squared error: how far off is our predicted action from the expert's?
                    loss.backward()   # calculate gradients — how should each weight change to reduce the error?
                    optimizer.step()  # apply those gradients — actually update the weights
