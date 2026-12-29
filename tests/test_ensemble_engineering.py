"""Tests of member scaling, position gradients and physical node comparisons."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from lss.engineering.ensemble import RelativeDistances, movement_agreement
from hpc.experiments.lens_ae1_ensemble_v1.compare import collect


class TestEnsembleEngineering(unittest.TestCase):
    def test_independent_cv_rescaling_and_rotation(self):
        x = torch.tensor([[2., -1.], [4., 3.], [-3., -2.]], dtype=torch.double, requires_grad=True)
        ref = torch.tensor([[1., 0.], [0., 2.], [-1., 0.]], dtype=torch.double)
        matrices = x.new_tensor([[[0., .3], [-.3, 0.]], [[-5., 0.], [0., 5.]], [[1., 0.], [0., 1.]]])
        offset = x.new_tensor([[30., -5.], [10., 0.], [0., 0.]])

        def transform(z):
            return torch.einsum('sij,sj->si', matrices, z) + offset

        objective = RelativeDistances(x, ref)
        changed = RelativeDistances(transform(x), transform(ref))
        torch.testing.assert_close(objective(x), x.new_ones(3))
        y = x + x.new_tensor([-.1, .3])
        torch.testing.assert_close(objective(y), changed(transform(y)))
        grad = torch.autograd.grad(objective(y).mean(), x)[0]
        actual = torch.autograd.grad(changed(transform(y)).mean(), x)[0]
        torch.testing.assert_close(grad, actual)
        torch.testing.assert_close(grad, (2 / 3) * (y - ref) / ((x - ref) ** 2).sum(dim=1, keepdim=True))

    def test_disagreement_does_not_cancel_a_member_or_hide_in_rankings(self):
        moves = torch.zeros(3, 20, 2, dtype=torch.double)
        moves[0, :2, 0] = 1
        moves[1] = -2 * moves[0]
        moves[2, 2:4, 1] = 1
        result = movement_agreement(moves)
        self.assertAlmostEqual(result['cosine'], -1 / 3)
        self.assertAlmostEqual(result['min_cosine'], -1.)
        self.assertAlmostEqual(result['top_overlap'], 1 / 3)
        self.assertEqual(result['top_chance'], .1)
        self.assertEqual(result['top_nodes'], [[0, 1], [0, 1], [2, 3]])

    def test_missing_or_degenerate_members(self):
        x = torch.zeros(3, 2)
        with self.assertRaises(ValueError):
            RelativeDistances(x, x)
        with self.assertRaises(ValueError):
            RelativeDistances(x, x + 1)(x[:2])
        with self.assertRaises(ValueError):
            movement_agreement(torch.zeros(3, 10, 2))


class TestMatchedEnsembleResults(unittest.TestCase):
    def test_single_average_and_unanimous_conversion_are_distinct(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            baseline = out / 'baseline.csv'
            baseline.write_text(
                'source,index,high,original,AE1_123,AE1_456,AE1_1024\n'
                'node_low,200,True,0.30,-0.20,0.10,-0.20\n'
                'node_low,201,False,0.40,-0.10,-0.02,-0.04\n'
            )
            complete = dict(source='node_low', index=200, case='node_200', high=True,
                            box_original=.3, box_edited=-.15, boundary_reduction=.4,
                            valid=True, response_sha256='verified')
            failed = dict(source='node_low', index=201, case='node_201', high=False,
                          box_original=.4, valid=False, error='invalid geometry')
            summary = collect([complete, failed], out, baseline)
            group = summary['node_low']
            self.assertEqual((group['valid'], group['attempts']), (1, 2))
            self.assertEqual(group['ensemble_better_than_mean'], 1)
            self.assertEqual(group['ensemble_better_than_all_three'], 0)
            self.assertAlmostEqual(group['means_on_valid_pairs']['paired_extra_reduction'], .05)
            high = summary['high']['node_low']
            self.assertEqual(high['ensemble_positive_to_negative'], 1)
            self.assertEqual(high['single_all_three_positive_to_negative'], 0)
            with (out / 'networks.csv').open() as stream:
                rows = list(csv.DictReader(stream))
                self.assertEqual(rows[1]['failure'], 'invalid geometry')
            with self.assertRaises(ValueError):
                collect([complete, complete], out, baseline)
            with self.assertRaises(ValueError):
                collect([dict(complete, box_original=-.3)], out, baseline)
