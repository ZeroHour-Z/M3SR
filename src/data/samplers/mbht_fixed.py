
from .base import AbstractNegativeSampler


class MBHTFixedNegativeSampler(AbstractNegativeSampler):

    ITEM_COUNT = 31239
    CANDIDATES = [
        101, 11, 14, 493, 163, 593, 1464, 12, 297, 123,
        754, 790, 243, 250, 508, 673, 1161, 523, 41, 561,
        2126, 196, 1499, 1093, 1138, 1197, 745, 1431, 682, 1567,
        440, 1604, 145, 1109, 2146, 209, 2360, 426, 1756, 46,
        1906, 520, 3956, 447, 1593, 1119, 894, 2561, 381, 939,
        213, 1343, 733, 554, 2389, 1191, 1330, 1264, 2466, 2072,
        1024, 2015, 739, 144, 1004, 314, 1868, 3276, 1184, 866,
        1020, 2940, 5966, 3805, 221, 11333, 5081, 685, 87, 2458,
        415, 669, 1336, 3419, 2758, 2300, 1681, 2876, 2612, 2405,
        585, 702, 3876, 1416, 466, 7628, 572, 3385, 220, 772,
    ]

    @classmethod
    def code(cls):
        return "mbht_fixed"

    def get_negative_samples(self):
        return self.generate_negative_samples()

    def generate_negative_samples(self):
        if self.sample_size != len(self.CANDIDATES):
            raise ValueError("MBHT evaluation requires exactly 100 negative candidates.")
        if self.item_count != self.ITEM_COUNT:
            raise ValueError(
                "MBHT RetailRocket expects {} items, found {}.".format(
                    self.ITEM_COUNT, self.item_count
                )
            )

        return {user: self.CANDIDATES.copy() for user in sorted(self.val)}
