

import pytorch_lightning as pl
from typing import List, Union
from .datasets import dataset_factory
from .loaders import SequenceDataLoader

class RecDataModule(pl.LightningDataModule):
    def __init__(
        self,
        dataset_code: str = None,
        target_behavior: str = None,
        multi_behavior: Union[bool, List] = None,
        min_uc: int = None,
        num_items: int = None,
        max_len: int = None,
        mask_prob: float = None,
        num_workers: int = None,
        val_negative_sampler_code: str = None,
        val_negative_sample_size: int = None,
        train_batch_size: int = None,
        val_batch_size: int = None,
        predict_only_target: bool = None,
        eval_last_target_only: bool = False,
        eval_user_disjoint_split: bool = False,
        eval_dev_ratio: float = 0.2,
        eval_split_seed: int = 2027,
        eval_candidate_seed: int = None,
        input_only_target: bool = False,
        force_last_target_mask: bool = False,
        mask_behavior_on_mask: bool = False,
        mask_behavior_at_prediction: bool = False,
        eval_target_leave_two_out: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.dataset_code = dataset_code
        self.min_uc = min_uc
        self.target_behavior = target_behavior
        self.multi_behavior = multi_behavior
        self.num_items = num_items
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.num_workers = num_workers
        self.val_negative_sampler_code = val_negative_sampler_code
        self.val_negative_sample_size = val_negative_sample_size
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.predict_only_target = predict_only_target
        self.eval_last_target_only = eval_last_target_only
        self.eval_user_disjoint_split = eval_user_disjoint_split
        self.eval_dev_ratio = eval_dev_ratio
        self.eval_split_seed = eval_split_seed
        self.eval_candidate_seed = eval_candidate_seed
        self.input_only_target = input_only_target
        self.force_last_target_mask = force_last_target_mask
        self.mask_behavior_on_mask = mask_behavior_on_mask
        self.mask_behavior_at_prediction = mask_behavior_at_prediction
        self.eval_target_leave_two_out = eval_target_leave_two_out

    def setup(self, stage):
        self.dataset = dataset_factory(
            self.dataset_code,
            self.target_behavior,
            self.multi_behavior,
            self.min_uc,
            self.eval_last_target_only,
            self.eval_user_disjoint_split,
            self.eval_dev_ratio,
            self.eval_split_seed,
            self.eval_target_leave_two_out,
            )

        self.dataloader = SequenceDataLoader(
            self.dataset,
            self.max_len,
            self.mask_prob,
            self.num_items,
            self.num_workers,
            self.val_negative_sampler_code,
            self.val_negative_sample_size,
            self.eval_candidate_seed,
            self.train_batch_size,
            self.val_batch_size,
            self.predict_only_target,
            input_only_target=self.input_only_target,
            force_last_target_mask=self.force_last_target_mask,
            mask_behavior_on_mask=self.mask_behavior_on_mask,
            mask_behavior_at_prediction=self.mask_behavior_at_prediction,
        )

    def train_dataloader(self):
        return self.dataloader.get_train_loader()
    def val_dataloader(self):
        return self.dataloader.get_val_loader()
    def test_dataloader(self):
        return self.dataloader.get_test_loader()
