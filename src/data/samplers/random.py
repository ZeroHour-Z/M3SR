


from .base import AbstractNegativeSampler

from tqdm import trange

import numpy as np


class RandomNegativeSampler(AbstractNegativeSampler):
    @classmethod
    def code(cls):
        return 'random'

    def generate_negative_samples(self):
        negative_samples = {}
        rng = np.random.RandomState(self.seed) if self.seed is not None else np.random
        print('Sampling negative items')
        for user in trange(1, self.user_count+1):
            if user not in self.val.keys():
                continue
            seen = set(self.train[user])
            seen.update(self.val[user])

            samples = []
            for _ in range(self.sample_size):
                item = rng.choice(self.item_count) + 1
                while item in seen or item in samples:
                    item = rng.choice(self.item_count) + 1
                samples.append(item)

            negative_samples[user] = samples

        return negative_samples
