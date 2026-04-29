import numpy as np
import torch.nn as nn
import torch
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from utils.device import DEVICE


def get_all_embeddings(model, trajectories, device='cpu'):
    """Encode a list of trajectories into latent vectors."""
    model.eval()
    model.to(device)
    if not trajectories:
        proj_dim = model.projection_head[-1].out_features
        return torch.empty((0, proj_dim), dtype=torch.float32)
    latent_vectors = []
    with torch.no_grad():
        for traj in trajectories:
            t_batched = traj.unsqueeze(0).to(device)
            length = torch.tensor([traj.shape[0]])
            z = model(t_batched, length)
            latent_vectors.append(z.squeeze().cpu())
    return torch.stack(latent_vectors)

class LabeledTrajectoryDataset(Dataset):
    def __init__(self, trajectories, labels):
        """Store labeled trajectories for contrastive training."""
        self.trajectories = trajectories
        self.labels = labels

    def __len__(self):
        """Return the number of stored items."""
        return len(self.trajectories)

    def __getitem__(self, idx):
        """Return one labeled trajectory item."""
        return self.trajectories[idx], self.labels[idx]


def labeled_collate_fn(batch):
    """Pad labeled trajectories and preserve their labels."""
    trajectories = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    padded_batch = pad_sequence(trajectories, batch_first=True, padding_value=0.0)
    lengths = torch.tensor([len(traj) for traj in trajectories], dtype=torch.long)
    return padded_batch, lengths, labels


def _augment_trajectory(trajectory: torch.Tensor, noise_std: float) -> torch.Tensor:
    """Return a noisy copy of one trajectory."""
    augmented = trajectory.detach().clone().float()
    if noise_std > 0:
        augmented = augmented + torch.randn_like(augmented) * noise_std
    return augmented


def build_augmented_contrastive_dataset(
    trajectories,
    *,
    num_views: int = 2,
    noise_std: float = 0.01,
):
    """Build augmented trajectory views for contrastive learning."""
    views = []
    labels = []
    for label, trajectory in enumerate(trajectories):
        base = trajectory.detach().clone().float()
        for _ in range(max(2, num_views)):
            views.append(_augment_trajectory(base, noise_std=noise_std))
            labels.append(label)
    return LabeledTrajectoryDataset(views, labels)


def supervised_contrastive_loss(embeddings, labels, temperature=0.1):
    """Compute the supervised contrastive loss for a batch."""
    embeddings = F.normalize(embeddings, dim=1)
    logits = torch.matmul(embeddings, embeddings.T) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    labels = labels.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(embeddings.device)
    logits_mask = torch.ones_like(mask)
    logits_mask.fill_diagonal_(0.0)
    mask = mask * logits_mask

    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-9)

    positive_counts = mask.sum(dim=1)
    valid = positive_counts > 0
    if not torch.any(valid):
        # Keep the computation graph connected so backward() remains valid
        # even if a batch accidentally contains no positive pairs.
        return embeddings.sum() * 0.0

    mean_log_prob_pos = (mask * log_prob).sum(dim=1) / positive_counts.clamp_min(1.0)
    return -mean_log_prob_pos[valid].mean()


class ContrastiveTrajectoryEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, expert_demos, proj_dim=16, num_layers=1):
        """Initialize the trajectory encoder and projection head."""
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)

        # The Projection Head maps the hidden state to the final embedding space
        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, proj_dim)
        )

        self.expert_demos = expert_demos

    def forward(self, x, lengths):
        """Encode padded trajectories into embeddings."""
        packed_input = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed_input)
        z = hidden[-1]
        return self.projection_head(z)

    def compare_against_expert(self, potential_noisy):
        """Compare candidate trajectories against expert references."""
        if not potential_noisy:
            return np.array([], dtype=np.float32)
        if not self.expert_demos:
            return np.zeros(len(potential_noisy), dtype=np.float32)

        def get_knn_similarity(query_z, reference_z, k=5):
            """Average each query's top-k cosine similarities."""
            sims = []
            for z in query_z:
                sim = F.cosine_similarity(z.unsqueeze(0), reference_z)
                top_k_sim = torch.topk(sim, min(k, len(reference_z))).values.mean().item()
                sims.append(top_k_sim)
            return np.array(sims)

        expert_z = get_all_embeddings(self, self.expert_demos, device=DEVICE)
        test_z = get_all_embeddings(self, potential_noisy, device=DEVICE)

        similarities = get_knn_similarity(test_z, expert_z, k=5)
        return similarities

    def encode_segments(self, segments, device='cpu'):
        """Encode a list of fixed-length or variable-length segments."""
        return get_all_embeddings(self, segments, device=device)

    @property
    def proj_dim(self) -> int:
        """Return the projection output dimension."""
        return self.projection_head[-1].out_features

    def checkpoint_payload(self) -> dict:
        """Serialize the encoder and its reference trajectories."""
        return {
            "state_dict": self.state_dict(),
            "input_dim": self.lstm.input_size,
            "hidden_dim": self.lstm.hidden_size,
            "proj_dim": self.proj_dim,
            "num_layers": self.lstm.num_layers,
            "expert_demos": [traj.detach().cpu() for traj in self.expert_demos],
        }

    @classmethod
    def from_checkpoint_payload(cls, payload: dict) -> "ContrastiveTrajectoryEncoder":
        """Restore an encoder from checkpoint data."""
        model = cls(
            input_dim=payload["input_dim"],
            hidden_dim=payload["hidden_dim"],
            expert_demos=[traj.detach().clone().float() for traj in payload.get("expert_demos", [])],
            proj_dim=payload.get("proj_dim", 16),
            num_layers=payload.get("num_layers", 1),
        )
        model.load_state_dict(payload["state_dict"])
        return model


def train_supervised_contrastive(
    model: ContrastiveTrajectoryEncoder,
    trajectories,
    *,
    epochs: int,
    learning_rate: float,
    batch_size: int = 64,
    temperature: float = 0.1,
    noise_std: float = 0.01,
    num_views: int = 2,
    device: str | torch.device = "cpu",
) -> list[float]:
    """Train the encoder with supervised contrastive loss."""
    if len(trajectories) < 2:
        return []

    dataset = build_augmented_contrastive_dataset(
        trajectories,
        num_views=num_views,
        noise_std=noise_std,
    )
    effective_batch_size = min(batch_size, len(dataset))
    dataloader = DataLoader(
        dataset,
        batch_size=effective_batch_size,
        # Keep views for the same label adjacent so every batch is much less
        # likely to lose all positive pairs when the reference set grows.
        shuffle=False,
        collate_fn=labeled_collate_fn,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.to(device)
    losses: list[float] = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        batches = 0
        for trajectories_batch, lengths, labels in dataloader:
            trajectories_batch = trajectories_batch.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            embeddings = model(trajectories_batch, lengths)
            loss = supervised_contrastive_loss(embeddings, labels, temperature=temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            batches += 1

        mean_loss = epoch_loss / max(batches, 1)
        losses.append(mean_loss)
        print(f"  encoder epoch {epoch + 1}/{epochs} | loss={mean_loss:.4f}")

    return losses
