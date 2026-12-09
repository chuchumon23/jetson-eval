from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import SOURCE_FRAME_COUNT, TRAIN_END_INDEX, VAL_END_INDEX, raw_split


def test_nominal_chronological_boundaries():
    assert SOURCE_FRAME_COUNT == 3547
    assert TRAIN_END_INDEX == 2128
    assert VAL_END_INDEX == 2837
    assert raw_split(0) == "train"
    assert raw_split(2127) == "train"
    assert raw_split(2128) == "val"
    assert raw_split(2836) == "val"
    assert raw_split(2837) == "test"
    assert raw_split(3546) == "test"
