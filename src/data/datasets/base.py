


RAW_DATASET_ROOT_FOLDER = 'data'

import pandas as pd
from tqdm import tqdm
tqdm.pandas()

from abc import *
import hashlib
from pathlib import Path
import pickle
import random

class AbstractDataset(metaclass=ABCMeta):
    def __init__(self,
            target_behavior,
            multi_behavior,
            min_uc,
            eval_last_target_only=False,
            eval_user_disjoint_split=False,
            eval_dev_ratio=0.2,
            eval_split_seed=2027,
            eval_target_leave_two_out=False,
        ):
        self.target_behavior = target_behavior
        self.multi_behavior = multi_behavior
        self.min_uc = min_uc
        self.eval_last_target_only = eval_last_target_only
        self.eval_user_disjoint_split = eval_user_disjoint_split
        self.eval_dev_ratio = eval_dev_ratio
        self.eval_split_seed = eval_split_seed
        self.eval_target_leave_two_out = eval_target_leave_two_out
        self.bmap = None
        assert self.min_uc >= 2, 'Need at least 2 items per user for validation and test'
        if self.eval_user_disjoint_split and not self.eval_last_target_only:
            raise ValueError('eval_user_disjoint_split requires eval_last_target_only=True.')
        if self.eval_target_leave_two_out and self.eval_user_disjoint_split:
            raise ValueError(
                'eval_target_leave_two_out already provides validation and test '
                'answers for each eligible user and cannot be combined with '
                'eval_user_disjoint_split.'
            )
        if not 0.0 < self.eval_dev_ratio < 1.0:
            raise ValueError('eval_dev_ratio must be strictly between 0 and 1.')
        self.split = (
            'target_leave_two_out'
            if self.eval_target_leave_two_out
            else 'leave_one_out'
        )
        self.eval_split_metadata = None

    @classmethod
    @abstractmethod
    def code(cls):
        pass

    @classmethod
    def raw_code(cls):
        return cls.code()

    @abstractmethod
    def load_df(self):
        pass

    def load_dataset(self):
        self.preprocess()
        dataset_path = self._get_preprocessed_dataset_path()
        dataset = pickle.load(dataset_path.open('rb'))
        self._validate_behavior_map(dataset, dataset_path)
        return dataset

    def preprocess(self):
        dataset_path = self._get_preprocessed_dataset_path()
        if dataset_path.is_file():
            print('Already preprocessed. Skip preprocessing')
            return
        if not dataset_path.parent.is_dir():
            dataset_path.parent.mkdir(parents=True)
        df = self.load_df()
        df = self.make_implicit(df)
        df = self.filter_triplets(df)
        df, umap, smap, bmap = self.densify_index(df)
        self.bmap = bmap
        split_data = self.split_df(df, len(umap))
        train, train_b, val, val_b, val_num = split_data[:5]
        dataset = {'train': train,
                   'val': val,
                   'train_b': train_b,
                   'val_b': val_b,
                   'val_num': val_num,
                   'umap': umap,
                   'smap': smap,
                   'bmap': bmap}
        if len(split_data) == 8:
            test, test_b, test_num = split_data[5:]
            dataset.update({'test': test,
                            'test_b': test_b,
                            'test_num': test_num})
        elif len(split_data) == 12:
            (
                test,
                test_b,
                test_num,
                val_history,
                val_history_b,
                test_history,
                test_history_b,
            ) = split_data[5:]
            dataset.update({
                'test': test,
                'test_b': test_b,
                'test_num': test_num,
                'val_history': val_history,
                'val_history_b': val_history_b,
                'test_history': test_history,
                'test_history_b': test_history_b,
            })
        if self.eval_split_metadata is not None:
            dataset['eval_split_metadata'] = self.eval_split_metadata
        with dataset_path.open('wb') as f:
            pickle.dump(dataset, f)

    def make_implicit(self, df):
        print('Behavior selection')
        if self.multi_behavior:
            pass
        else:
            df = df[df['behavior'] == self.target_behavior]
        return df

    def filter_triplets(self, df):
        print('Filtering triplets')
        if self.min_uc > 0:
            user_sizes = df.groupby('uid').size()
            good_users = user_sizes.index[user_sizes >= self.min_uc]
            df = df[df['uid'].isin(good_users)]
        return df

    def densify_index(self, df):
        print('Densifying index')
        umap = {u: (i+1) for i, u in enumerate(sorted(set(df['uid'])))}
        smap = {s: (i+1) for i, s in enumerate(sorted(set(df['item_id'])))}
        bmap = {b: (i+1) for i, b in enumerate(self._ordered_behaviors(set(df['behavior'])))}
        df['uid'] = df['uid'].map(umap)
        df['item_id'] = df['item_id'].map(smap)
        df['behavior'] = df['behavior'].map(bmap)
        return df, umap, smap, bmap

    def _ordered_behaviors(self, behaviors):
        behaviors = set(behaviors)
        preferred_orders = {
            'taobao': ['pv', 'fav', 'buy', 'cart'],
            'ijcai': ['pv', 'buy', 'cart', 'fav'],
        }
        preferred = preferred_orders.get(self.code(), [])
        ordered = [b for b in preferred if b in behaviors]
        ordered.extend(sorted(behaviors - set(ordered)))
        return ordered

    def _validate_behavior_map(self, dataset, dataset_path):
        bmap = dataset.get('bmap')
        if not bmap:
            return
        expected = {b: (i + 1) for i, b in enumerate(self._ordered_behaviors(set(bmap)))}
        if bmap != expected:
            raise ValueError(
                'Cached behavior map at {} is {}, expected {}. '
                'Remove or regenerate this preprocessed cache before running experiments.'
                .format(dataset_path, bmap, expected)
            )

    def split_df(self, df, user_count):
        if self.split == 'leave_one_out':
            print('Splitting')
            user_group = df.groupby('uid')

            user2items = user_group.progress_apply(lambda d: list(d['item_id']))
            user2behaviors = user_group.progress_apply(lambda d: list(d['behavior']))
            train, train_b, val, val_b = {}, {}, {}, {}
            test, test_b = {}, {}
            dev_users = None
            if self.eval_user_disjoint_split:
                target_code = self.bmap[self.target_behavior]
                eligible_users = [
                    user for user in range(1, user_count + 1)
                    if user2behaviors[user][-1] == target_code
                ]
                dev_users = self._stratified_dev_users(
                    eligible_users,
                    user2behaviors,
                )
            for user in range(1, user_count+1):
                items = user2items[user]
                behaviors = user2behaviors[user]
                if self.eval_last_target_only:
                    should_eval = behaviors[-1] == self.bmap[self.target_behavior]
                else:


                    eval_all_behaviors = self.multi_behavior or self.target_behavior in [None, 'all', '*']
                    should_eval = eval_all_behaviors or behaviors[-1] == self.bmap[self.target_behavior]
                if should_eval:
                    train[user] = items[:-1]
                    train_b[user] = behaviors[:-1]
                    if dev_users is None or user in dev_users:
                        val[user] = items[-1:]
                        val_b[user] = behaviors[-1:]
                    else:
                        test[user] = items[-1:]
                        test_b[user] = behaviors[-1:]
                else:
                    train[user] = items
                    train_b[user] = behaviors
            if dev_users is not None:
                split_payload = 'dev:' + ','.join(map(str, sorted(val)))
                split_payload += '\ntest:' + ','.join(map(str, sorted(test)))
                self.eval_split_metadata = {
                    'eligible_users': len(val) + len(test),
                    'dev_users': len(val),
                    'test_users': len(test),
                    'dev_ratio': self.eval_dev_ratio,
                    'split_seed': self.eval_split_seed,
                    'split_sha256': hashlib.sha256(split_payload.encode('ascii')).hexdigest(),
                }
                return train, train_b, val, val_b, len(val), test, test_b, len(test)
            return train, train_b, val, val_b, len(val)
        elif self.split == 'leave_two_out':
            print('Splitting')
            user_group = df.groupby('uid')
            user2items = user_group.progress_apply(lambda d: list(d['item_id']))
            user2behaviors = user_group.progress_apply(lambda d: list(d['behavior']))
            train, train_b, val, val_b, test, test_b = {}, {}, {}, {}, {}, {}
            eval_all_behaviors = self.multi_behavior or self.target_behavior in [None, 'all', '*']
            for user in range(1, user_count+1):
                items = user2items[user]
                behaviors = user2behaviors[user]
                if eval_all_behaviors or behaviors[-1] == self.bmap[self.target_behavior]:
                    train[user], val[user], test[user] = items[:-2], items[-2:-1], items[-1:]
                    train_b[user], val_b[user], test_b[user] = behaviors[:-2], behaviors[-2:-1], behaviors[-1:]
                else:
                    train[user] = items
                    train_b[user] = behaviors
            return train, train_b, val, val_b, len(val), test, test_b, len(test)
        elif self.split == 'target_leave_two_out':
            print('Splitting by the last two target-behavior interactions')
            user_group = df.groupby('uid')
            user2items = user_group.progress_apply(lambda d: list(d['item_id']))
            user2behaviors = user_group.progress_apply(lambda d: list(d['behavior']))
            train, train_b, val, val_b, test, test_b = {}, {}, {}, {}, {}, {}
            val_history, val_history_b = {}, {}
            test_history, test_history_b = {}, {}
            target_code = self.bmap[self.target_behavior]

            for user in range(1, user_count + 1):
                items = user2items[user]
                behaviors = user2behaviors[user]
                target_positions = [
                    index
                    for index, behavior in enumerate(behaviors)
                    if behavior == target_code
                ]
                if len(target_positions) < 2:
                    train[user] = items
                    train_b[user] = behaviors
                    continue

                val_index, test_index = target_positions[-2:]
                train[user] = items[:val_index]
                train_b[user] = behaviors[:val_index]
                val_history[user] = items[:val_index]
                val_history_b[user] = behaviors[:val_index]
                val[user] = items[val_index:val_index + 1]
                val_b[user] = behaviors[val_index:val_index + 1]

                test_history[user] = items[:test_index]
                test_history_b[user] = behaviors[:test_index]
                test[user] = items[test_index:test_index + 1]
                test_b[user] = behaviors[test_index:test_index + 1]

            self.eval_split_metadata = {
                'protocol': 'target_leave_two_out',
                'eligible_users': len(val),
                'validation_answer': 'penultimate_target_interaction',
                'test_answer': 'last_target_interaction',
            }
            return (
                train,
                train_b,
                val,
                val_b,
                len(val),
                test,
                test_b,
                len(test),
                val_history,
                val_history_b,
                test_history,
                test_history_b,
            )
        else:
            raise NotImplementedError

    def _stratified_dev_users(self, eligible_users, user2behaviors):
        if len(eligible_users) < 2:
            raise ValueError('At least two eligible users are required for a dev/test split.')

        target_code = self.bmap[self.target_behavior]
        history_lengths = {
            user: len(user2behaviors[user]) - 1 for user in eligible_users
        }
        target_counts = {
            user: sum(b == target_code for b in user2behaviors[user][:-1])
            for user in eligible_users
        }

        def quartile_thresholds(values):
            ordered = sorted(values)
            return [ordered[((len(ordered) - 1) * q) // 4] for q in (1, 2, 3)]

        def bin_value(value, thresholds):
            return sum(value > threshold for threshold in thresholds)

        length_thresholds = quartile_thresholds(history_lengths.values())
        target_thresholds = quartile_thresholds(target_counts.values())
        strata = {}
        for user in eligible_users:
            key = (
                bin_value(history_lengths[user], length_thresholds),
                bin_value(target_counts[user], target_thresholds),
            )
            strata.setdefault(key, []).append(user)

        rng = random.Random(self.eval_split_seed)
        dev_users = set()
        for key in sorted(strata):
            users = sorted(strata[key])
            rng.shuffle(users)
            dev_count = int(round(len(users) * self.eval_dev_ratio))
            if len(users) > 1:
                dev_count = min(max(dev_count, 1), len(users) - 1)
            dev_users.update(users[:dev_count])

        if not dev_users:
            dev_users.add(min(eligible_users))
        if len(dev_users) == len(eligible_users):
            dev_users.remove(max(dev_users))
        return dev_users

    def _get_rawdata_root_path(self):
        return Path(RAW_DATASET_ROOT_FOLDER)

    def _get_preprocessed_root_path(self):
        root = self._get_rawdata_root_path()
        return root.joinpath('preprocessed')

    def _get_preprocessed_folder_path(self):
        preprocessed_root = self._get_preprocessed_root_path()
        if not self.eval_user_disjoint_split:
            folder_name = '{}-min_uc{}-target_B{}_MB{}-evalLastTargetOnly{}-split{}' \
                .format(
                    self.code(),
                    self.min_uc,
                    self.target_behavior,
                    self.multi_behavior,
                    self.eval_last_target_only,
                    self.split,
                )
            return preprocessed_root.joinpath(folder_name)
        folder_name = '{}-min_uc{}-target_B{}_MB{}-evalLastTargetOnly{}-evalUserSplit{}-devRatio{}-splitSeed{}-split{}' \
            .format(
                self.code(),
                self.min_uc,
                self.target_behavior,
                self.multi_behavior,
                self.eval_last_target_only,
                self.eval_user_disjoint_split,
                self.eval_dev_ratio,
                self.eval_split_seed,
                self.split,
            )
        return preprocessed_root.joinpath(folder_name)

    def _get_preprocessed_dataset_path(self):
        folder = self._get_preprocessed_folder_path()
        return folder.joinpath('dataset.pkl')
