

from ..samplers import negative_sampler_factory

from abc import *


class BaseDataLoader(metaclass=ABCMeta):
    def __init__(self,
            dataset,
            val_negative_sampler_code,
            val_negative_sample_size,
            eval_candidate_seed=None,
            ):
        save_folder = dataset._get_preprocessed_folder_path()
        dataset = dataset.load_dataset()
        self.train = dataset['train']
        self.val = dataset['val']
        self.train_b = dataset['train_b']
        self.val_b = dataset['val_b']
        self.val_num = dataset['val_num']
        self.val_history = dataset.get('val_history', self.train)
        self.val_history_b = dataset.get('val_history_b', self.train_b)
        self.test = dataset.get('test')
        self.test_b = dataset.get('test_b')
        self.test_num = dataset.get('test_num')
        self.test_history = dataset.get('test_history')
        self.test_history_b = dataset.get('test_history_b')
        self.umap = dataset['umap']
        self.smap = dataset['smap']
        self.bmap = dataset['bmap']
        self.user_count = len(self.umap)
        self.item_count = len(self.smap)
        self.behavior_count = len(self.bmap)

        self.full_ranking_eval = val_negative_sampler_code == 'full'
        if self.full_ranking_eval:
            self.val_negative_samples = None
        else:
            val_negative_sampler = negative_sampler_factory(val_negative_sampler_code, self.val_history, self.val,
                                                             self.user_count, self.item_count,
                                                             val_negative_sample_size,
                                                             save_folder,
                                                             save_name='dev-{}-seed{}'.format(
                                                                 val_negative_sampler_code,
                                                                 eval_candidate_seed,
                                                             ) if eval_candidate_seed is not None else None,
                                                             seed=eval_candidate_seed,
                                                             frequency_data=self.train)
            self.val_negative_samples = val_negative_sampler.get_negative_samples()

        self.test_negative_samples = None
        if self.test is not None and not self.full_ranking_eval:
            test_history = self.test_history or {
                user: list(self.train.get(user, [])) + list(self.val.get(user, []))
                for user in self.test
            }
            test_negative_sampler = negative_sampler_factory(val_negative_sampler_code, test_history, self.test,
                                                             self.user_count, self.item_count,
                                                             val_negative_sample_size,
                                                             save_folder,
                                                             save_name='test-{}-seed{}'.format(
                                                                 val_negative_sampler_code,
                                                                 eval_candidate_seed,
                                                             ) if eval_candidate_seed is not None else 'test-' + val_negative_sampler_code,
                                                             seed=eval_candidate_seed,
                                                             frequency_data=self.train)
            self.test_negative_samples = test_negative_sampler.get_negative_samples()


    @abstractmethod
    def get_train_loader(self):
        pass

    @abstractmethod
    def get_val_loader(self):
        pass
