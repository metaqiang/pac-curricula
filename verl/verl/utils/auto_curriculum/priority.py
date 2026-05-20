from typing import Any
from collections import defaultdict, deque
import random

import numpy as np
import torch

import verl.utils.torch_functional as verl_F

def get_bandit_priority(*args, **kwargs):
    assert 'type' in kwargs, 'type is required for initializing bandit priority'
    type = kwargs['type']
    if type == 'joint':
        return JointBandit(*args, **kwargs)
    else:
        raise ValueError(f'Invalid type: {type}')

class BasePriority:

    def __init__(self, *args, **kwargs):
        pass

    def update(self, *args, **kwargs):
        pass

    def reset(self, *args, **kwargs):
        pass
    
    def __call__(self, *args, **kwargs):
        raise NotImplementedError


class DifficultyPriority(BasePriority):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, data: dict[str, Any]):
        return data['extra_info']['difficulty']


class ReverseDifficultyPriority(BasePriority):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(self, data: dict[str, Any]):
        return -data['extra_info']['difficulty']

class BanditPriority(BasePriority):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.temperature = kwargs.get('temperature', 1.0)
        self.learning_rate = kwargs.get('lr', 0.1)
        self.epsilon = kwargs.get('epsilon', 0.1)
        self.method = kwargs.get('method', 'boltzmann')
        self.objective = kwargs.get('objective', 'adv')
        self.feature = kwargs.get('feature', ['difficulty'])

        # Parameters for 'modulated_adv' objective
        self.valp_reversed = kwargs.get('valp_reversed', False)
        self.modulated_adv_signal = kwargs.get('modulated_adv_signal', 'adv_valp')

        # Per-task advantage normalization for bandit signal
        self.normalize_adv_by_task = kwargs.get('normalize_adv_by_task', False)
        self.normalize_min_samples = kwargs.get('normalize_min_samples', 4)

        # Step-level buffer size for modulated_adv (number of training steps to keep)
        self.cold_start_steps = kwargs.get('cold_start_steps', 50)
        self.sample_buffer_size = kwargs.get('sample_buffer_size', 16)

        # Thompson Sampling parameters
        self.ts_sigma_prior = kwargs.get('ts_sigma_prior', 1.0)
        # Observation standard deviation for the Gaussian posterior update.
        self.ts_sigma_obs = kwargs.get('ts_sigma_obs', 1.0)
        # Additive posterior variance used to track non-stationary utilities.
        self.ts_drift = kwargs.get('ts_drift', 0.02)

        # UCB parameters. L_d is the mean absolute advantage over the most
        # recent samples from each arm.
        self.ucb_window_size = kwargs.get('ucb_window_size', 300)

        if type(self.feature) == str:
            self.feature = [self.feature]

        assert 'dataset' in kwargs, 'dataset is required for initializing bandit priority'

        self.init_bandit(kwargs['dataset'])
        self.is_pac = self.objective == 'modulated_adv'

        self.q_values = np.zeros(self.num_arms)
        self.step_count = 0
    
    def __call__(self, data: dict[str, Any]):
        return random.random()



    def get_metrics(self):
        q_vals = {f'bandit/{group}_q_value': self.q_values[self.group_to_arm[group]] for group in self.group_to_arm}
        distribution = self.get_probs(self.method)
        probs = {f'bandit/{group}_prob': distribution[arm] for group, arm in self.group_to_arm.items()}
        metrics = {**q_vals, **probs}
        if self.objective == 'modulated_adv':
            valp = self.compute_valp()
            norm_valp = self._normalize_progress(valp)
            cold_start_progress = 0.0 if self.step_count < self.cold_start_steps else 1.0
            metrics['bandit/cold_start_progress'] = cold_start_progress
            for group in self.group_to_arm:
                arm = self.group_to_arm[group]
                metrics[f'bandit/{group}_valp'] = float(valp[arm])
                metrics[f'bandit/{group}_progress_norm'] = float(norm_valp[arm])
                metrics[f'bandit/{group}_adv_signal'] = self._adv_signal(arm)
                metrics[f'bandit/{group}_utility'] = self._modulated_utility(arm, norm_valp)
        if self.method in ('thompson', 'ots'):
            for group in self.group_to_arm:
                arm = self.group_to_arm[group]
                metrics[f'bandit/{group}_ts_mu'] = self.ts_mu[arm]
                metrics[f'bandit/{group}_ts_sigma'] = self.ts_sigma[arm]
        if self.method == 'ucb':
            ucb_l_values = self.compute_ucb_l_values()
            ucb_scores = self.compute_ucb_scores()
            metrics['bandit/total_sample_count'] = int(self.total_sample_count)
            for group in self.group_to_arm:
                arm = self.group_to_arm[group]
                metrics[f'bandit/{group}_l_value'] = ucb_l_values[arm]
                metrics[f'bandit/{group}_ucb_score'] = ucb_scores[arm]
                metrics[f'bandit/{group}_sample_count'] = int(self.arm_sample_counts[arm])
        return metrics

    def _adv_signal(self, arm):
        means = [value for value in self.adv_step_buffer[arm] if value is not None]
        return float(np.mean(means)) if means else 0.0

    def compute_valp(self):
        """Signed reward slopes on a common time axis, preserving unsampled steps."""
        valp = np.zeros(self.num_arms)
        for arm, history in self.reward_history.items():
            observed = [(i, value) for i, value in enumerate(history) if value is not None]
            if len(observed) < max(2, self.sample_buffer_size // 2):
                continue
            steps, rewards = zip(*observed)
            x = np.asarray(steps) / (len(history) - 1)
            x -= x.mean()
            y = np.asarray(rewards)
            valp[arm] = np.dot(x, y - y.mean()) / np.dot(x, x)
        return valp

    def _normalize_progress(self, slopes):
        if self.valp_reversed:
            slopes = -slopes
        return slopes / (np.abs(slopes).sum() + 1e-9)

    def _modulated_utility(self, arm, norm_valp):
        adv_signal = self._adv_signal(arm)
        if self.modulated_adv_signal == 'adv_valp':
            return float(adv_signal * (1.0 + norm_valp[arm]))
        elif self.modulated_adv_signal == 'valp_only':
            return float(norm_valp[arm])
        elif self.modulated_adv_signal == 'adv_only':
            return float(adv_signal)
        else:
            raise ValueError(f'Invalid modulated_adv_signal: {self.modulated_adv_signal}')

    def init_bandit(self, dataset):

        self.idx_to_group = {idx: self.data_to_group(item) for idx, item in enumerate(dataset)}
        self.group_to_idx = {group: [] for group in self.idx_to_group.values()}
        for idx, group in self.idx_to_group.items():
            self.group_to_idx[group].append(idx)
        self.arm_to_group = {i: key for i, key in enumerate(self.group_to_idx.keys())}
        self.group_to_arm = {key: i for i, key in enumerate(self.group_to_idx.keys())}
        self.num_arms = len(self.group_to_idx)

        self.arm_to_idx = {i: [] for i in range(self.num_arms)}
        for group, arm in self.group_to_arm.items():
            self.arm_to_idx[arm].extend(self.group_to_idx[group])

        if self.objective == 'progress':
            self.group_to_last_reward = {group: 0 for group in self.group_to_idx.keys()}

        # Reward history per arm for VALP computation (used by 'modulated_adv' objective)
        # Store one mean per step, or None if the arm was not selected.
        self.reward_history = {i: deque(maxlen=self.sample_buffer_size) for i in range(self.num_arms)}

        # Per-arm advantage step buffer for modulated_adv objective
        self.adv_step_buffer = {i: deque(maxlen=self.sample_buffer_size) for i in range(self.num_arms)}

        # Thompson Sampling posterior: Q_i ~ N(ts_mu_i, ts_sigma_i^2)
        self.ts_mu = np.zeros(self.num_arms)
        self.ts_sigma = np.full(self.num_arms, self.ts_sigma_prior)
        self.arm_sample_counts = np.zeros(self.num_arms, dtype=np.int64)
        self.total_sample_count = 0

        # Per-arm sample-level |advantage| buffer for UCB L_d estimates.
        self.ucb_adv_history = {i: deque(maxlen=self.ucb_window_size) for i in range(self.num_arms)}


    def compute_ucb_l_values(self):
        l_values = np.zeros(self.num_arms, dtype=np.float64)
        for arm in range(self.num_arms):
            history = self.ucb_adv_history[arm]
            if len(history) > 0:
                l_values[arm] = float(np.mean(history))
        return l_values

    def compute_ucb_scores(self):
        counts = self.arm_sample_counts.astype(np.float64)
        exploration = np.sqrt(2.0 * np.log(float(self.total_sample_count) + 1.0) / (counts + 1.0))
        return self.compute_ucb_l_values() + exploration

    def update_ucb_adv_history(self, data_info, adv, response_mask):
        sample_abs_adv = verl_F.masked_mean(adv.abs(), response_mask, axis=-1)
        for data, adv_val in zip(data_info, sample_abs_adv):
            group = self.extra_info_to_group(data)
            if group in self.group_to_arm:
                arm = self.group_to_arm[group]
                self.ucb_adv_history[arm].append(adv_val.item())

    def get_probs(self, method: str):
        if method == 'uniform' or (self.is_pac and self.step_count < self.cold_start_steps):
            return np.ones(self.num_arms) / self.num_arms
        elif method == 'boltzmann':
            weights = np.exp((self.q_values - self.q_values.max()) / self.temperature)
            return weights / weights.sum()
        elif method == 'normalized_q':
            assert all(self.q_values >= 0), 'q_values should be non-negative for normalized_q method'
            clip_q_values = np.maximum(self.q_values, 0.01)
            probs = clip_q_values / np.sum(clip_q_values)
            return probs
        elif method == 'greedy':
            return np.exp(self.q_values / self.temperature) / np.sum(np.exp(self.q_values / self.temperature))
        elif method in ('thompson', 'ots'):
            if self.is_pac and method == 'thompson':
                # Estimate probabilities for logging without advancing the training RNG.
                draws = np.random.RandomState(0).normal(self.ts_mu, self.ts_sigma, (10000, self.num_arms))
                return np.bincount(draws.argmax(axis=1), minlength=self.num_arms) / len(draws)
            # Estimate selection probability via Monte Carlo sampling from posterior
            num_mc = 10000
            counts = np.zeros(self.num_arms)
            for _ in range(num_mc):
                if method == 'ots':
                    samples = self.ts_mu + np.abs(np.random.normal(0, self.ts_sigma))
                else:
                    samples = np.random.normal(self.ts_mu, self.ts_sigma)
                counts[np.argmax(samples)] += 1
            return counts / num_mc
        elif method == 'ucb':
            scores = np.maximum(self.compute_ucb_scores(), 0.0)
            total_score = scores.sum()
            if total_score < 1e-12:
                return np.ones(self.num_arms) / self.num_arms
            return scores / total_score
        else:
            raise ValueError(f'Invalid sample method: {method}')

    def sample_arms(self, num_samples: int):
        if self.method == 'uniform' or (self.is_pac and self.step_count < self.cold_start_steps):
            probs = np.ones(self.num_arms) / self.num_arms
            arms = np.random.choice(self.num_arms, size=num_samples, p=probs)
        elif self.method == 'boltzmann':
            probs = self.get_probs('boltzmann')
            arms = np.random.choice(self.num_arms, size=num_samples, p=probs)
        elif self.method == 'normalized_q':
            probs = self.get_probs('normalized_q')
            arms = np.random.choice(self.num_arms, size=num_samples, p=probs)
        elif self.method == 'greedy':
            arms_list = []
            for i in range(num_samples):
                if random.random() < self.epsilon:
                    max_arm = np.argmax(self.q_values)
                    arm_to_sample = random.randint(0, self.num_arms - 1)
                    while arm_to_sample == max_arm:
                        arm_to_sample = random.randint(0, self.num_arms - 1)
                    arms_list.append(arm_to_sample)
                else:
                    arms_list.append(np.argmax(self.q_values))
            arms = np.array(arms_list)
        elif self.is_pac and self.method == 'thompson':
            draws = np.random.normal(self.ts_mu, self.ts_sigma, size=(num_samples, self.num_arms))
            arms = draws.argmax(axis=1)
        elif self.method in ('thompson', 'ots'):
            probs = self.get_probs(self.method)
            arms = np.random.choice(self.num_arms, size=num_samples, p=probs)
        elif self.method == 'ucb':
            probs = self.get_probs('ucb')
            arms = np.random.choice(self.num_arms, size=num_samples, p=probs)
        else:
            raise ValueError(f'Invalid sample method: {self.method}')

        # Track per-arm sample counts
        sampled_counts = np.bincount(arms, minlength=self.num_arms)
        self.arm_sample_counts += sampled_counts
        self.total_sample_count += int(sampled_counts.sum())
        return arms

    def update(self, *args, **kwargs):
        if self.method == 'uniform':
            return  # No Q-value updates for uniform sampling baseline
        assert 'data_info' in kwargs, 'data_info is required for updating bandit priority'
        assert 'adv' in kwargs, 'adv is required for updating bandit priority'

        response_mask = kwargs['response_mask']


        data_info = kwargs['data_info']
        if self.method == 'ucb':
            self.update_ucb_adv_history(data_info, kwargs['adv'], response_mask)

        if self.objective in ['adv', 'unnormalized_adv']:
            if self.objective == 'adv':
                obj = kwargs['adv']
            else:
                obj = kwargs['unnormalized_adv']
            
            obj = verl_F.masked_mean(obj.abs(), response_mask, axis=-1)

            group_to_obj = defaultdict(list)
            for data, obj_val in zip(data_info, obj):
                group = self.extra_info_to_group(data)
                group_to_obj[group].append(obj_val.item())
            for group, obj_vals in group_to_obj.items():
                group_to_obj[group] = np.mean(np.abs(obj_vals)) # New Q-value is the mean of the absolute advantages


        elif self.objective == 'progress':
            assert 'rewards' in kwargs, 'rewards is required for updating bandit priority'
            rewards = kwargs['rewards']
            sequence_reward = rewards.sum(-1)
            group_to_reward = defaultdict(list)
            for data, reward in zip(data_info, sequence_reward):
                group = self.extra_info_to_group(data)
                group_to_reward[group].append(reward.item())


            group_to_obj = {}
            for group, rewards in self.group_to_last_reward.items():
                if group in group_to_reward:
                    group_to_reward[group] = np.mean(group_to_reward[group])
                else:
                    group_to_reward[group] = rewards
                group_to_obj[group] = group_to_reward[group] - self.group_to_last_reward[group]
                self.group_to_last_reward[group] = group_to_reward[group]

        elif self.objective == 'modulated_adv':
            # Channel 1: |advantage| — instant learning signal
            obj = kwargs['adv']
            if self.normalize_adv_by_task:
                per_sample_adv = verl_F.masked_mean(obj, response_mask, axis=-1)
                group_to_raw = defaultdict(list)
                for data, adv_val in zip(data_info, per_sample_adv):
                    group = self.extra_info_to_group(data)
                    group_to_raw[group].append(adv_val.item())
                # Z-score normalize within each group
                group_to_adv = {}
                for group, vals in group_to_raw.items():
                    vals = np.array(vals)
                    if len(vals) >= self.normalize_min_samples:
                        std = vals.std()
                        if std > 1e-8:
                            vals = (vals - vals.mean()) / (std + 1e-6)
                    group_to_adv[group] = np.abs(vals).tolist()
            else:
                obj = verl_F.masked_mean(obj.abs(), response_mask, axis=-1)
                group_to_adv = defaultdict(list)
                for data, obj_val in zip(data_info, obj):
                    group = self.extra_info_to_group(data)
                    group_to_adv[group].append(obj_val.item())

            # Use the same completed steps for learnability and reward progress.
            group_to_rwd = defaultdict(list)
            for data, reward in zip(data_info, kwargs['rewards'].sum(-1)):
                group_to_rwd[self.extra_info_to_group(data)].append(reward.item())
            for group, arm in self.group_to_arm.items():
                adv = group_to_adv.get(group)
                rewards = group_to_rwd.get(group)
                self.adv_step_buffer[arm].append(np.mean(adv) if adv else None)
                self.reward_history[arm].append(np.mean(rewards) if rewards else None)

            valp = self._normalize_progress(self.compute_valp())
            group_to_obj = {}
            for group in group_to_adv:
                arm = self.group_to_arm[group]
                group_to_obj[group] = self._modulated_utility(arm, valp)

        else:
            raise ValueError(f'Invalid objective: {self.objective}')
        
        new_qs = np.zeros(self.num_arms)
        observed_arms = set()
        # Count actual samples per arm in this batch
        batch_arm_counts = defaultdict(int)
        for data in data_info:
            group = self.extra_info_to_group(data)
            if group in self.group_to_arm:
                batch_arm_counts[self.group_to_arm[group]] += 1
        for group, obj_vals in group_to_obj.items():
            arm = self.group_to_arm[group]
            new_qs[arm] = obj_vals
            observed_arms.add(arm)
        if self.method == 'ucb':
            self.q_values = self.compute_ucb_l_values()
        else:
            self.update_q_values(new_qs, observed_arms=observed_arms)

        if self.method in ('thompson', 'ots'):
            sigma_obs_sq = self.ts_sigma_obs ** 2
            total_batch = sum(batch_arm_counts.values())
            uniform_count = total_batch / self.num_arms
            for arm in observed_arms:
                prior_var = self.ts_sigma[arm] ** 2
                n_eff = batch_arm_counts[arm] / uniform_count
                post_var = 1.0 / (1.0 / prior_var + n_eff / sigma_obs_sq)
                post_mu = post_var * (self.ts_mu[arm] / prior_var + n_eff * new_qs[arm] / sigma_obs_sq)
                self.ts_mu[arm] = post_mu
                self.ts_sigma[arm] = np.sqrt(post_var)
            # Non-stationarity: add the configured drift variance directly.
            self.ts_sigma = np.sqrt(self.ts_sigma ** 2 + self.ts_drift)

        self.step_count += 1

    def update_q_values(self, new_q_values: np.ndarray, observed_arms=None):
        if observed_arms is None:
            self.q_values = (1 - self.learning_rate) * self.q_values + self.learning_rate * new_q_values
            return
        for arm in observed_arms:
            self.q_values[arm] = (1 - self.learning_rate) * self.q_values[arm] + self.learning_rate * new_q_values[arm]


class JointBandit(BanditPriority):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


    def extra_info_to_group(self, extra_info):
        return '-'.join([str(extra_info[feature]) for feature in self.feature])

    def data_to_group(self, data):
        if 'difficulty' in data['extra_info']:
            assert int(data['extra_info']['difficulty']) == float(data['extra_info']['difficulty']) # make sure difficulty is an integer
        return self.extra_info_to_group(data['extra_info'])
        
