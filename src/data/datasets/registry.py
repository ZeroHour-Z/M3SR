


from .taobao import TaobaoDataset
from .ijcai import IjcaiDataset
from .mbht_retail import MBHTRetailDataset

DATASETS = {
    TaobaoDataset.code(): TaobaoDataset,
    IjcaiDataset.code(): IjcaiDataset,
    MBHTRetailDataset.code(): MBHTRetailDataset,
}


def dataset_factory(
        dataset_code,
        target_behavior,
        multi_behavior,
        min_uc,
        eval_last_target_only=False,
        eval_user_disjoint_split=False,
        eval_dev_ratio=0.2,
        eval_split_seed=2027,
        eval_target_leave_two_out=False,
        ):
    if dataset_code not in DATASETS:
        available = ', '.join(sorted(DATASETS))
        raise KeyError('Unknown dataset_code: {}. Available datasets: {}'.format(dataset_code, available))
    dataset = DATASETS[dataset_code]
    return dataset(
        target_behavior,
        multi_behavior,
        min_uc,
        eval_last_target_only,
        eval_user_disjoint_split,
        eval_dev_ratio,
        eval_split_seed,
        eval_target_leave_two_out,
    )
