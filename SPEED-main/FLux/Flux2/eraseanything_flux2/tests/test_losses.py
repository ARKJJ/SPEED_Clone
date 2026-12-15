import math
import unittest

import torch

from utils.calc_loss import attention_deactivation_loss
from utils.calc_loss import esd_loss
from utils.calc_loss import flow_matching_loss
from utils.infoNCE import calculate_steer_loss
from utils.infoNCE import reverse_self_contrastive_loss


class LossTest(unittest.TestCase):
    def test_esd_matches_original_target(self):
        edited = torch.tensor([2.0])
        target = torch.tensor([2.0])
        null = torch.tensor([1.0])
        loss = esd_loss(edited, target, null, negative_guidance=1.0)
        self.assertAlmostEqual(loss.item(), 4.0)

    def test_attention_loss_is_finite_and_positive(self):
        attention = torch.rand(1, 2, 3, 2)
        loss = attention_deactivation_loss(attention)
        self.assertGreaterEqual(loss.item(), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_flow_matching_uses_mean_mse(self):
        prediction = torch.tensor([1.0, 3.0])
        target = torch.tensor([2.0, 1.0])
        self.assertAlmostEqual(
            flow_matching_loss(prediction, target).item(), 2.5
        )

    def test_paper_rsc_pushes_away_from_synonym(self):
        center = torch.tensor([[1.0, 0.0]])
        synonym = torch.tensor([[1.0, 0.0]])
        irrelevant = [torch.tensor([[1.0, 0.0]]) for _ in range(3)]
        loss = reverse_self_contrastive_loss(
            center, synonym, irrelevant, temperature=0.07
        )
        self.assertAlmostEqual(loss.item(), -math.log(3.0), places=5)

    def test_paper_rsc_moves_center_toward_irrelevant_and_away_synonym(self):
        center = torch.tensor(
            [[[0.5, 0.8660254]]],
            requires_grad=True,
        )
        synonym = torch.tensor([[[1.0, 0.0]]])
        irrelevant = [
            torch.tensor([[[0.0, 1.0]]]),
            torch.tensor([[[0.8, 0.6]]]),
            torch.tensor([[[-0.2, 0.9797959]]]),
        ]

        def similarities():
            center_vector = torch.nn.functional.normalize(
                center.mean(1),
                dim=1,
            )
            synonym_vector = torch.nn.functional.normalize(
                synonym.mean(1),
                dim=1,
            )
            irr_average = torch.stack(
                [
                    torch.nn.functional.normalize(item.mean(1), dim=1)
                    for item in irrelevant
                ],
                dim=1,
            ).mean(1)
            return (
                (center_vector * synonym_vector).sum(-1).mean(),
                (center_vector * irr_average).sum(-1).mean(),
            )

        before_synonym, before_irrelevant = similarities()
        loss = calculate_steer_loss(
            center,
            synonym,
            irrelevant,
            temperature=0.07,
        )
        loss.backward()
        with torch.no_grad():
            center -= 0.05 * center.grad
        after_synonym, after_irrelevant = similarities()

        self.assertLess(after_synonym.item(), before_synonym.item())
        self.assertGreater(after_irrelevant.item(), before_irrelevant.item())


if __name__ == "__main__":
    unittest.main()
