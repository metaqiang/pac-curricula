import unittest
from unittest.mock import patch

import numpy as np
import torch

from verl.utils.auto_curriculum.priority import JointBandit


class BanditPriorityTest(unittest.TestCase):
    def make_bandit(self, objective, method, **options):
        dataset = [{'extra_info': {'type': task}} for task in ('math', 'code', 'logic')]
        options.setdefault('temperature', 0.2)
        options.setdefault('lr', 1.0)
        return JointBandit(dataset=dataset, feature=['type'], objective=objective,
                           method=method, **options)

    def test_boltzmann_uses_full_softmax_for_every_objective(self):
        for objective in ('adv', 'progress', 'modulated_adv'):
            with self.subTest(objective=objective):
                bandit = self.make_bandit(objective, 'boltzmann', cold_start_steps=0)
                bandit.q_values[:] = [1.0, 0.4, 0.0]
                expected = torch.softmax(torch.tensor(bandit.q_values) / bandit.temperature, dim=0).numpy()
                np.testing.assert_allclose(bandit.get_probs('boltzmann'), expected)
                with patch('numpy.random.choice', return_value=np.array([0])) as choose:
                    bandit.sample_arms(1)
                    np.testing.assert_allclose(choose.call_args.kwargs['p'], expected)

    def test_posterior_sampling_zero_variance(self):
        for method in ('thompson', 'ots'):
            with self.subTest(method=method):
                bandit = self.make_bandit('adv', method)
                bandit.ts_mu[:] = [0.0, 1.0, 0.0]
                bandit.ts_sigma[:] = 0.0
                np.testing.assert_array_equal(bandit.get_probs(method), [0.0, 1.0, 0.0])

    def test_pac_cold_start_and_posterior(self):
        bandit = self.make_bandit('modulated_adv', 'thompson',
                                  cold_start_steps=2, sample_buffer_size=2)
        adv = torch.tensor([[-1.0], [0.5], [0.0]])
        info = [{'type': task} for task in ('math', 'code', 'logic')]
        for step in range(2):
            np.testing.assert_allclose(bandit.get_probs('thompson'), [1 / 3] * 3)
            bandit.update(data_info=info, adv=adv, response_mask=torch.ones_like(adv),
                          rewards=torch.tensor([[float(step)], [0.0], [0.0]]))
        self.assertGreater(bandit.ts_mu[0], bandit.ts_mu[1])
        with patch('numpy.random.normal', return_value=np.eye(3)):
            np.testing.assert_array_equal(bandit.sample_arms(3), [0, 1, 2])

    def test_unobserved_arms_preserve_q_values(self):
        bandit = self.make_bandit('adv', 'boltzmann', lr=0.5)
        bandit.q_values[:] = [0.8, 0.6, 0.4]
        adv = torch.tensor([[1.0], [0.2]])
        info = [{'type': 'math'}, {'type': 'logic'}]
        bandit.update(data_info=info, adv=adv, response_mask=torch.ones_like(adv))
        np.testing.assert_allclose(bandit.q_values, [0.9, 0.6, 0.3])

    def test_metrics_log_raw_and_normalized_progress_and_utility(self):
        bandit = self.make_bandit('modulated_adv', 'thompson',
                                  cold_start_steps=2, sample_buffer_size=2)
        adv = torch.tensor([[1.0], [0.5], [0.5]])
        info = [{'type': task} for task in ('math', 'code', 'logic')]
        rewards_seq = [
            torch.tensor([[0.0], [0.0], [1.0]]),
            torch.tensor([[0.6], [0.2], [1.0]]),
        ]
        for rewards in rewards_seq:
            bandit.update(data_info=info, adv=adv, response_mask=torch.ones_like(adv), rewards=rewards)

        metrics = bandit.get_metrics()
        self.assertAlmostEqual(metrics['bandit/math_valp'], 0.6, places=6)
        self.assertAlmostEqual(metrics['bandit/code_valp'], 0.2, places=6)
        self.assertAlmostEqual(metrics['bandit/logic_valp'], 0.0, places=6)
        self.assertAlmostEqual(metrics['bandit/math_progress_norm'], 0.75, places=6)
        self.assertAlmostEqual(metrics['bandit/code_progress_norm'], 0.25, places=6)
        self.assertAlmostEqual(metrics['bandit/logic_progress_norm'], 0.0, places=6)
        self.assertAlmostEqual(metrics['bandit/math_utility'], 1.0 * (1.0 + 0.75), places=6)
        self.assertAlmostEqual(metrics['bandit/code_utility'], 0.5 * (1.0 + 0.25), places=6)
        self.assertAlmostEqual(metrics['bandit/logic_utility'], 0.5 * (1.0 + 0.0), places=6)

    def test_modulated_adv_boltzmann_after_cold_start(self):
        bandit = self.make_bandit('modulated_adv', 'boltzmann',
                                  cold_start_steps=2, sample_buffer_size=2, temperature=1.0, lr=1.0)
        adv = torch.tensor([[1.0], [0.5], [0.0]])
        info = [{'type': task} for task in ('math', 'code', 'logic')]
        for step in range(2):
            np.testing.assert_allclose(bandit.get_probs('boltzmann'), [1 / 3] * 3)
            bandit.update(data_info=info, adv=adv, response_mask=torch.ones_like(adv),
                          rewards=torch.tensor([[float(step)], [0.0], [0.0]]))
        expected = np.exp(bandit.q_values - bandit.q_values.max())
        expected /= expected.sum()
        np.testing.assert_allclose(bandit.get_probs('boltzmann'), expected)
