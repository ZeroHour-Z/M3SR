
import pickle

from .base import AbstractDataset


class MBHTRetailDataset(AbstractDataset):

    SOURCE_NAME = "retail_beh"
    EXPECTED_ITEM_COUNT = 31239
    EXPECTED_BEHAVIOR_COUNT = 4

    @classmethod
    def code(cls):
        return "retailrocket_mbht"

    def load_df(self):
        raise NotImplementedError("The MBHT RetailRocket protocol uses released splits.")

    def _source_path(self, split):
        return (
            self._get_rawdata_root_path()
            / self.SOURCE_NAME
            / "{}.{}.inter".format(self.SOURCE_NAME, split)
        )

    @staticmethod
    def _iter_rows(path):
        with path.open(encoding="utf-8") as handle:
            header = next(handle).rstrip("\n")
            expected = (
                "session_id:token\titem_id_list:token_seq\t"
                "item_type_list:token_seq\titem_id:token"
            )
            if header != expected:
                raise ValueError("Unexpected MBHT header in {}: {}".format(path, header))
            for line_number, line in enumerate(handle, start=2):
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 4:
                    raise ValueError(
                        "Expected four tab-separated fields in {}:{}.".format(
                            path, line_number
                        )
                    )
                _, item_text, behavior_text, answer = fields
                items = item_text.split()
                behaviors = behavior_text.split()
                if len(items) != len(behaviors):
                    raise ValueError(
                        "Item/behavior length mismatch in {}:{}.".format(
                            path, line_number
                        )
                    )
                yield items, behaviors, answer

    @staticmethod
    def _assign_if_new(mapping, token):
        if token not in mapping:
            mapping[token] = len(mapping) + 1

    def preprocess(self):
        dataset_path = self._get_preprocessed_dataset_path()
        if dataset_path.is_file():
            print("Already preprocessed. Skip preprocessing")
            return
        dataset_path.parent.mkdir(parents=True, exist_ok=True)

        train_path = self._source_path("train")
        test_path = self._source_path("test")
        for path in (train_path, test_path):
            if not path.is_file():
                raise FileNotFoundError(
                    "Missing MBHT benchmark file: {}. See README.md for the required processed split."
                    .format(path)
                )
        item_map = {}
        for path in (train_path, test_path):
            for _, _, answer in self._iter_rows(path):
                self._assign_if_new(item_map, answer)

        behavior_map = {}
        for path in (train_path, test_path):
            for items, behaviors, _ in self._iter_rows(path):
                for item in items:
                    self._assign_if_new(item_map, item)
                for behavior in behaviors:
                    self._assign_if_new(behavior_map, behavior)

        if len(item_map) != self.EXPECTED_ITEM_COUNT:
            raise ValueError(
                "Expected {} MBHT RetailRocket items, found {}.".format(
                    self.EXPECTED_ITEM_COUNT, len(item_map)
                )
            )
        if len(behavior_map) != self.EXPECTED_BEHAVIOR_COUNT:
            raise ValueError(
                "Expected {} MBHT RetailRocket behaviors, found {}.".format(
                    self.EXPECTED_BEHAVIOR_COUNT, len(behavior_map)
                )
            )
        if behavior_map.get("0") != 3:
            raise ValueError(
                "The released target behavior must map to code 3, found {}."
                .format(behavior_map.get("0"))
            )

        target_code = behavior_map["0"]
        train, train_b = {}, {}
        for user, (items, behaviors, answer) in enumerate(
            self._iter_rows(train_path), start=1
        ):
            train[user] = [item_map[item] for item in items] + [item_map[answer]]
            train_b[user] = [behavior_map[b] for b in behaviors] + [target_code]

        val_history, val_history_b, val, val_b = {}, {}, {}, {}
        for user, (items, behaviors, answer) in enumerate(
            self._iter_rows(test_path), start=1
        ):
            val_history[user] = [item_map[item] for item in items]
            val_history_b[user] = [behavior_map[b] for b in behaviors]
            val[user] = [item_map[answer]]
            val_b[user] = [target_code]

        behavior_names = {"buy": target_code}
        for raw_code, mapped_code in sorted(
            behavior_map.items(), key=lambda pair: pair[1]
        ):
            if raw_code != "0":
                behavior_names["behavior_{}".format(raw_code)] = mapped_code

        max_users = max(len(train), len(val))
        dataset = {
            "train": train,
            "train_b": train_b,
            "val": val,
            "val_b": val_b,
            "val_history": val_history,
            "val_history_b": val_history_b,
            "val_num": len(val),
            "test": val,
            "test_b": val_b,
            "test_history": val_history,
            "test_history_b": val_history_b,
            "test_num": len(val),
            "umap": {user: user for user in range(1, max_users + 1)},
            "smap": item_map,
            "bmap": behavior_names,
        }
        with dataset_path.open("wb") as handle:
            pickle.dump(dataset, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def _validate_behavior_map(self, dataset, dataset_path):
        if dataset.get("bmap", {}).get("buy") != 3:
            raise ValueError(
                "Cached MBHT RetailRocket data at {} has an invalid target code."
                .format(dataset_path)
            )
