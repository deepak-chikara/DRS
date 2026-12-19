"""Leg-side height mapping tests."""

from drs.fusion.calibration import StumpPoints
from drs.fusion.height import build_height_profile, pixel_to_height_sample, predict_post_pad_path


def _leg_stumps_side_on() -> StumpPoints:
    """Side-on: length along X, ground near y=400."""
    return StumpPoints(
        striker_off=(100, 400),
        striker_leg=(100, 405),
        bowler_off=(500, 400),
        bowler_leg=(500, 405),
    )


def test_pixel_to_height_decreases_as_y_decreases():
    """Higher in the image (smaller y) → greater height above ground."""
    stumps = _leg_stumps_side_on()
    near_ground = pixel_to_height_sample(200, 390, stumps, frame_h=480)
    high_ball = pixel_to_height_sample(200, 300, stumps, frame_h=480)
    assert near_ground is not None and high_ball is not None
    assert high_ball.height_m > near_ground.height_m


def test_build_height_profile_from_track():
    stumps = _leg_stumps_side_on()
    pixels = [(120, 380), (220, 340), (320, 300)]
    profile = build_height_profile(pixels, stumps, frame_h=480)
    assert len(profile) == 3
    assert all(0.0 <= h <= 3.0 for _, h in profile)
    assert profile[-1][0] > profile[0][0]


def test_predict_post_pad_extends_profile():
    profile = [(0.5, 0.6), (0.55, 0.5)]
    extended = predict_post_pad_path(profile, steps=5)
    assert len(extended) == 6
    assert extended[-1][0] > profile[-1][0]
