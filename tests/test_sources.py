import numpy as np

from drs.sources import frame_for_archive, limit_frame_size


def test_limit_frame_size_downscales_8k_portrait():
    frame = np.zeros((7680, 4320, 3), dtype=np.uint8)
    out = limit_frame_size(frame)
    assert out.shape == (1920, 1080, 3)


def test_limit_frame_size_keeps_small_frames():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert limit_frame_size(frame) is frame


def test_archive_copy_is_smaller_than_an_8k_frame():
    frame = np.zeros((4320, 7680, 3), dtype=np.uint8)
    stored = frame_for_archive(frame)
    assert max(stored.shape[:2]) == 1920
    assert stored is not frame
