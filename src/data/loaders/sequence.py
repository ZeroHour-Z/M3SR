


from .base import BaseDataLoader

import torch
import numpy as np
import torch.utils.data as data_utils

class SequenceDataLoader(BaseDataLoader):
    def __init__(
            self,
            dataset,
            seg_len,
            mask_prob,
            num_items,
            num_workers,
            val_negative_sampler_code,
            val_negative_sample_size,
            eval_candidate_seed,
            train_batch_size,
            val_batch_size,
            predict_only_target=False,
            input_only_target=False,
            force_last_target_mask=False,
            mask_behavior_on_mask=False,
            mask_behavior_at_prediction=False,
        ):
        super().__init__(dataset,
            val_negative_sampler_code,
            val_negative_sample_size,
            eval_candidate_seed)
        self.mbht_customized_eval = val_negative_sampler_code == 'mbht_fixed'
        self.input_only_target = input_only_target
        self.target_code = self.bmap.get('buy', self.bmap.get('purchase', self.bmap.get('pos', 1)))
        self.user_purchase_count = {
            user: sum(1 for b in behaviors if b == self.target_code)
            for user, behaviors in self.train_b.items()
        }
        counts = sorted(self.user_purchase_count.values())
        if counts:
            low_idx = max(0, min(len(counts) - 1, len(counts) // 3))
            high_idx = max(0, min(len(counts) - 1, (2 * len(counts)) // 3))
            self.purchase_group_thresholds = (counts[low_idx], counts[high_idx])
        else:
            self.purchase_group_thresholds = (0, 0)
        self.seg_len = seg_len
        self.mask_prob = mask_prob
        self.num_items = num_items
        self.num_workers = num_workers
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.predict_only_target = predict_only_target
        self.force_last_target_mask = force_last_target_mask
        self.mask_behavior_on_mask = mask_behavior_on_mask
        self.mask_behavior_at_prediction = mask_behavior_at_prediction

    def get_train_loader(self):
        dataset = self._get_train_dataset()
        dataloader = data_utils.DataLoader(dataset, batch_size=self.train_batch_size,
                                           shuffle=True, num_workers=self.num_workers)
        return dataloader

    def _get_train_dataset(self):
        dataset = MaskedSequenceDataset(
            self.train,
            self.train_b,
            self.seg_len,
            self.mask_prob,
            self.num_items,
            self.target_code,
            self.predict_only_target,
            self.input_only_target,
            self.force_last_target_mask,
            self.mask_behavior_on_mask,
        )
        return dataset

    def get_val_loader(self):
        dataset = self._get_eval_dataset()
        dataloader = data_utils.DataLoader(dataset, batch_size=self.val_batch_size,
                                           shuffle=False, num_workers=self.num_workers)
        return dataloader

    def _get_eval_dataset(self):
        dataset = CandidateRankingDataset(
            self.val_history,
            self.val_history_b,
            self.val,
            self.val_b,
            self.val_num,
            self.seg_len,
            self.num_items,
            self.target_code,
            self.val_negative_samples,
            self.user_purchase_count,
            self.purchase_group_thresholds,
            self.input_only_target,
            self.full_ranking_eval,
            self.mask_behavior_at_prediction,
            self.mbht_customized_eval,
        )
        return dataset

    def get_test_loader(self):
        dataset = self._get_test_dataset()
        dataloader = data_utils.DataLoader(dataset, batch_size=self.val_batch_size,
                                           shuffle=False, num_workers=self.num_workers)
        return dataloader

    def _get_test_dataset(self):
        if self.test is None:
            raise ValueError('Current dataset does not provide a test split.')
        test_history = self.test_history or {
            user: list(self.train.get(user, [])) + list(self.val.get(user, []))
            for user in self.test
        }
        test_history_b = self.test_history_b or {
            user: list(self.train_b.get(user, [])) + list(self.val_b.get(user, []))
            for user in self.test
        }
        dataset = CandidateRankingDataset(
            test_history,
            test_history_b,
            self.test,
            self.test_b,
            self.test_num,
            self.seg_len,
            self.num_items,
            self.target_code,
            self.test_negative_samples,
            self.user_purchase_count,
            self.purchase_group_thresholds,
            self.input_only_target,
            self.full_ranking_eval,
            self.mask_behavior_at_prediction,
            self.mbht_customized_eval,
        )
        return dataset

class MaskedSequenceDataset(data_utils.Dataset):
    def __init__(self, u2seq, u2b, max_len, mask_prob, num_items, target_code, predict_only_target, input_only_target=False, force_last_target_mask=False, mask_behavior_on_mask=False):
        self.u2seq = u2seq
        self.u2b = u2b
        self.users = sorted(self.u2seq.keys())
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.num_items = num_items
        self.target_code = target_code
        self.predict_only_target = predict_only_target
        self.input_only_target = input_only_target
        self.force_last_target_mask = force_last_target_mask
        self.mask_behavior_on_mask = mask_behavior_on_mask

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        user = self.users[index]
        seq = self.u2seq[user]
        b_seq = self.u2b[user]



        if self.input_only_target:
            filtered = [(s, b) for s, b in zip(seq, b_seq) if b == self.target_code]
            if filtered:
                seq, b_seq = map(list, zip(*filtered))
            else:
                seq, b_seq = [], []

        tokens = []
        behaviors = []
        labels = []
        behavior_labels = []
        for position, (s, b) in enumerate(zip(seq, b_seq)):
            prob = np.random.rand()
            force_mask = (
                self.force_last_target_mask
                and position == len(seq) - 1
                and b == self.target_code
            )
            should_mask = force_mask or (
                prob < self.mask_prob
                and (not self.predict_only_target or b == self.target_code)
            )
            if should_mask:
                tokens.append(self.num_items+1)
                labels.append(s)
                behavior_labels.append(b)
            else:
                tokens.append(s)
                labels.append(0)
                behavior_labels.append(0)
            behaviors.append(0 if should_mask and self.mask_behavior_on_mask else b)

        if len(tokens) <= self.max_len or np.random.rand()<0.8:
            tokens = tokens[-self.max_len:]
            labels = labels[-self.max_len:]
            behaviors = behaviors[-self.max_len:]
            behavior_labels = behavior_labels[-self.max_len:]

            padding_len = self.max_len - len(tokens)

            tokens = [0] * padding_len + tokens
            labels = [0] * padding_len + labels
            behaviors = [0] * padding_len + behaviors
            behavior_labels = [0] * padding_len + behavior_labels
        else:
            begin_idx = np.random.randint(0, len(tokens)-self.max_len+1)
            tokens = tokens[begin_idx:begin_idx+self.max_len]
            labels = labels[begin_idx:begin_idx+self.max_len]
            behaviors = behaviors[begin_idx:begin_idx+self.max_len]
            behavior_labels = behavior_labels[begin_idx:begin_idx+self.max_len]

        output = {
            'input_ids':torch.LongTensor(tokens),
            'labels':torch.LongTensor(labels),
            'behaviors':torch.LongTensor(behaviors),
            'behavior_labels':torch.LongTensor(behavior_labels),
        }
        return output


class CandidateRankingDataset(data_utils.Dataset):
    def __init__(self, u2seq, u2b, u2answer, u2ab, val_num, max_len, num_items, target_code, negative_samples, user_purchase_count=None, purchase_group_thresholds=None, input_only_target=False, full_ranking_eval=False, mask_behavior_at_prediction=False, mbht_customized_eval=False):
        self.u2seq = u2seq
        self.u2b = u2b
        self.u2answer = u2answer
        self.users = sorted(self.u2answer.keys())
        self.u2ab = u2ab
        self.val_num = val_num
        self.max_len = max_len
        self.negative_samples = negative_samples
        self.num_items = num_items
        self.target_code = target_code
        self.user_purchase_count = user_purchase_count or {}
        self.purchase_group_thresholds = purchase_group_thresholds or (0, 0)
        self.input_only_target = input_only_target
        self.full_ranking_eval = full_ranking_eval
        self.mask_behavior_at_prediction = mask_behavior_at_prediction
        self.mbht_customized_eval = mbht_customized_eval
        self.max_history_len = max((len(self.u2seq[user]) for user in self.users), default=0)

    def _purchase_group(self, count):
        low_t, high_t = self.purchase_group_thresholds
        if count <= low_t:
            return 0
        if count <= high_t:
            return 1
        return 2

    def __len__(self):
        return self.val_num

    def __getitem__(self, index):
        user = self.users[index]
        seq = self.u2seq[user]
        answer = self.u2answer[user]
        if not self.full_ranking_eval:
            negs = self.negative_samples[user]
            candidates = answer + negs
            labels = [1] * len(answer) + [0] * len(negs)

        hist = seq
        hist_b = self.u2b[user]


        if self.input_only_target:
            filtered = [(s, b) for s, b in zip(hist, hist_b) if b == self.target_code]
            if filtered:
                hist, hist_b = map(list, zip(*filtered))
            else:
                hist, hist_b = [], []

        seq = list(hist) + [self.num_items + 1]
        seq = seq[-self.max_len:]





        prediction_behavior = 0 if self.mask_behavior_at_prediction else self.target_code
        seq_b = list(hist_b) + [prediction_behavior]
        seq_b = seq_b[-self.max_len:]
        padding_len = self.max_len - len(seq)
        seq = [0] * padding_len + seq
        seq_b = [0] * padding_len + seq_b

        purchase_count = self.user_purchase_count.get(user, 0)
        output = {
            'input_ids':torch.LongTensor(seq),
            'behaviors': torch.LongTensor(seq_b),
            'user_id': torch.LongTensor([user]),
            'purchase_count': torch.LongTensor([purchase_count]),
            'purchase_group': torch.LongTensor([self._purchase_group(purchase_count)]),
        }
        if self.full_ranking_eval:
            full_history = list(hist)
            history_padding = self.max_history_len - len(full_history)
            output['history_ids'] = torch.LongTensor(full_history + [0] * history_padding)
            output['answer_ids'] = torch.LongTensor(answer)
            output['full_ranking'] = torch.tensor(True)
        else:
            output['candidates'] = torch.LongTensor(candidates)
            output['labels'] = torch.LongTensor(labels)
            if self.mbht_customized_eval:
                output['mbht_customized_eval'] = torch.tensor(True)
        return output
