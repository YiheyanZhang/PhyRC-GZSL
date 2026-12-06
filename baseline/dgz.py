"""Strict-inductive DGZ adaptation for frozen hyperspectral features.

The generator uses DGZ attribute augmentation and the classifier uses the
paper's revised cross-entropy. Test features are never evaluated during fitting.
Official reference: cdb342/DGZ commit 0993e9d851a4afdb8baa8ed4a8c72630d42b3bf1.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from baseline.f_clswgan import Critic, Generator, _gradient_penalty, synthesize_features


class MappingClassifier(nn.Module):
    def __init__(self, attributes: torch.Tensor, feature_dim: int, hidden_dim: int):
        super().__init__()
        self.register_buffer("attributes", attributes)
        self.mapping = nn.Sequential(
            nn.Linear(attributes.shape[1], hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, feature_dim),
        )

    def weights(self) -> torch.Tensor:
        return F.normalize(self.mapping(self.attributes), dim=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(features, dim=1) @ self.weights().T


def revised_cross_entropy(
    features: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    seen_count: int,
    temperature: float,
    unseen_weight: float,
) -> torch.Tensor:
    """DGZ Eq. 6 without any test-set model selection."""
    logits = F.normalize(features, dim=1) @ F.normalize(weights, dim=1).T / temperature
    shifted = logits - logits.gather(1, labels[:, None])
    mask = torch.ones_like(shifted)
    seen_rows = labels < seen_count
    if seen_rows.any():
        mask[seen_rows, seen_count:] = 0
        top = logits[seen_rows].argmax(1)
        row_ids = seen_rows.nonzero(as_tuple=False).squeeze(1)
        unseen_top = top >= seen_count
        mask[row_ids[unseen_top], top[unseen_top]] = unseen_weight
    return torch.log((shifted.exp() * mask).sum(1).clamp_min(1e-12)).mean()


def train_dgz(
    seen_features: torch.Tensor,
    seen_labels: torch.Tensor,
    seen_attributes: torch.Tensor,
    all_attributes: torch.Tensor,
    *,
    seed: int,
    gan_epochs: int = 100,
    classifier_epochs: int = 60,
    batch_size: int = 512,
    synthetic_per_class: int = 100,
    noise_dim: int | None = None,
    hidden_dim: int = 512,
    critic_steps: int = 5,
    attribute_std: float = 0.08,
    temperature: float = 0.04,
    unseen_weight: float = 0.005,
    device: str | torch.device = "cpu",
) -> tuple[Generator, MappingClassifier]:
    if seen_features.ndim != 2 or len(seen_features) != len(seen_labels):
        raise ValueError("seen_features and seen_labels must contain matching samples")
    if len(seen_attributes) < 2 or len(all_attributes) <= len(seen_attributes):
        raise ValueError("all_attributes must contain Seen followed by Unseen classes")
    if seen_labels.min() < 0 or seen_labels.max() >= len(seen_attributes):
        raise ValueError("seen_labels must be contiguous indices into seen_attributes")

    torch.manual_seed(seed)
    device = torch.device(device)
    features = F.normalize(seen_features.float().to(device), dim=1)
    labels = seen_labels.long().to(device)
    seen_attributes = F.normalize(seen_attributes.float().to(device), dim=1)
    all_attributes = F.normalize(all_attributes.float().to(device), dim=1)
    paired_attributes = seen_attributes[labels]
    noise_dim = noise_dim or seen_attributes.shape[1]
    generator = Generator(features.shape[1], seen_attributes.shape[1], noise_dim, hidden_dim).to(device)
    critic = Critic(features.shape[1], seen_attributes.shape[1], hidden_dim).to(device)
    optimizer_g = torch.optim.Adam(generator.parameters(), 1e-4, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(critic.parameters(), 1e-4, betas=(0.5, 0.999))

    for _ in range(gan_epochs):
        for indices in torch.randperm(len(features), device=device).split(batch_size):
            real = features[indices]
            attributes = paired_attributes[indices]
            for _ in range(critic_steps):
                augmented = attributes + attribute_std * torch.randn_like(attributes)
                fake = generator(torch.randn(len(indices), noise_dim, device=device), augmented)
                loss_d = (
                    critic(fake.detach(), attributes).mean()
                    - critic(real, attributes).mean()
                    + 10.0 * _gradient_penalty(critic, real, fake.detach(), attributes)
                )
                optimizer_d.zero_grad()
                loss_d.backward()
                optimizer_d.step()
            augmented = attributes + attribute_std * torch.randn_like(attributes)
            fake = generator(torch.randn(len(indices), noise_dim, device=device), augmented)
            loss_g = -critic(fake, attributes).mean()
            optimizer_g.zero_grad()
            loss_g.backward()
            optimizer_g.step()

    unseen_features, unseen_labels = synthesize_features(
        generator, all_attributes[len(seen_attributes):], synthetic_per_class, seed + 1,
    )
    joint_features = torch.cat((features, unseen_features))
    joint_labels = torch.cat((labels, unseen_labels + len(seen_attributes)))
    classifier = MappingClassifier(all_attributes, features.shape[1], hidden_dim).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), 1e-4, betas=(0.5, 0.999))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.1)
    for _ in range(classifier_epochs):
        for indices in torch.randperm(len(joint_features), device=device).split(batch_size):
            loss = revised_cross_entropy(
                joint_features[indices], joint_labels[indices], classifier.weights(),
                len(seen_attributes), temperature, unseen_weight,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    return generator.eval(), classifier.eval()

