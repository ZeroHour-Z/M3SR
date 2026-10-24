

from .random import RandomNegativeSampler
from .mbht_fixed import MBHTFixedNegativeSampler


NEGATIVE_SAMPLERS = {
    RandomNegativeSampler.code(): RandomNegativeSampler,
    MBHTFixedNegativeSampler.code(): MBHTFixedNegativeSampler,
}

def negative_sampler_factory(
        code,
        train,
        val,
        user_count,
        item_count,
        sample_size,
        save_folder,
        save_name=None,
        seed=None,
        frequency_data=None,
        ):
    if code not in NEGATIVE_SAMPLERS:
        available = ', '.join(sorted(NEGATIVE_SAMPLERS))
        raise KeyError(
            'Unknown negative sampler: {}. Available samplers: {}'.format(
                code,
                available,
            )
        )
    negative_sampler = NEGATIVE_SAMPLERS[code]
    return negative_sampler(
        train,
        val,
        user_count,
        item_count,
        sample_size,
        save_folder,
        save_name,
        seed,
        frequency_data,
    )
