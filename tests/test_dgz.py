import unittest
from pathlib import Path

import torch

from baseline.evaluate_dgz import evaluate_split
from baseline.dgz import revised_cross_entropy, train_dgz


class DGZTests(unittest.TestCase):
    def test_evaluation_rejects_missing_backbone(self):
        with self.assertRaisesRegex(FileNotFoundError, "Backbone checkpoint"):
            evaluate_split(
                Path("missing-config"), Path("missing-backbone"),
                Path("missing-attributes"), Path("."), [1], 42,
            )

    def test_revised_loss_and_training_use_seen_visual_samples_only(self):
        features = torch.nn.functional.normalize(torch.tensor([
            [2.0, 0.1, 0.0, 0.0], [1.8, -0.1, 0.1, 0.0],
            [0.0, 2.0, 0.1, 0.0], [0.1, 1.8, -0.1, 0.0],
        ]), dim=1)
        labels = torch.tensor([0, 0, 1, 1])
        attributes = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
        weights = torch.nn.functional.normalize(torch.randn(3, 4), dim=1)

        loss = revised_cross_entropy(features, labels, weights, 2, 0.04, 0.05)
        generator, classifier = train_dgz(
            features, labels, attributes[:2], attributes, seed=7,
            gan_epochs=1, classifier_epochs=2, batch_size=4,
            synthetic_per_class=3, noise_dim=2, hidden_dim=8,
            critic_steps=1, device="cpu",
        )

        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(generator.noise_dim, 2)
        self.assertEqual(tuple(classifier(features).shape), (4, 3))

    def test_training_rejects_unseen_visual_labels(self):
        with self.assertRaisesRegex(ValueError, "seen_labels"):
            train_dgz(
                torch.randn(3, 4), torch.tensor([0, 1, 2]),
                torch.randn(2, 3), torch.randn(3, 3), seed=1,
                gan_epochs=1, classifier_epochs=1, device="cpu",
            )


if __name__ == "__main__":
    unittest.main()

