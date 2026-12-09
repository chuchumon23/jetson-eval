from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import EXPECTED_COUNT, EXPECTED_SPLIT_COUNTS, TRAIN_LAST, VAL_LAST


def test_temporal_60_20_20_contract():
    assert EXPECTED_COUNT == 3582
    assert TRAIN_LAST == 3148
    assert VAL_LAST == 3864
    assert EXPECTED_SPLIT_COUNTS == {
        "train": 2146,
        "val": 716,
        "test": 717,
        "ignore_occluded": 3,
    }
