"""Ball, pad, bat, pitch, and impact share one frame."""

import time

import numpy as np

from drs.detectors.hybrid import HybridDetector, analysis_frame
from drs.sources import FramePacket, ThreadedFrameGrabber
from drs.ui.display import _lift_dark_frame


def _detector() -> HybridDetector:
    return HybridDetector(
        detection_mode="color",
        hsv_values={"hmin": 10, "smin": 44, "vmin": 192, "hmax": 125, "smax": 114, "vmax": 255},
        rgb_lower=np.array([112, 0, 181]),
        rgb_upper=np.array([255, 255, 255]),
        canny1=100,
        canny2=200,
        detection_scale=0.35,
        pitch_cache_frames=30,
    )


def test_detectors_stamp_the_same_frame_index():
    detector = _detector()
    frame = np.full((360, 640, 3), 40, dtype=np.uint8)
    frame[200:340, 80:560] = (40, 140, 50)
    result = detector.process(frame, frame_index=17)
    assert result.frame_index == 17
    assert result.ball_frame_index == 17
    assert result.pad_frame_index == 17
    assert result.pitch_frame_index == 17
    assert result.pad_sighting is not None
    assert result.pad_sighting.frame_index == 17


def test_pitch_is_measured_on_the_current_frame():
    detector = _detector()
    green = np.full((360, 640, 3), 30, dtype=np.uint8)
    green[180:340, 40:600] = (40, 150, 45)
    bare = np.full((360, 640, 3), 30, dtype=np.uint8)
    first = detector.process(green, frame_index=0)
    second = detector.process(bare, frame_index=1)
    assert first.pitch_frame_index == 0
    assert second.pitch_frame_index == 1
    assert first.pitch_contours
    # A cached outline from the green frame must not survive onto the bare frame.
    assert second.pitch_contours != first.pitch_contours or not second.pitch_contours


def test_analysis_frame_is_shared_and_keeps_small_frames():
    small = np.zeros((360, 640, 3), dtype=np.uint8)
    out, sx, sy = analysis_frame(small)
    assert out is small
    assert sx == 1.0 and sy == 1.0
    tall = np.zeros((1920, 1080, 3), dtype=np.uint8)
    shrunk, sx, sy = analysis_frame(tall)
    assert max(shrunk.shape[:2]) == 960
    assert sx > 1.0 and sy > 1.0


def test_display_lift_keeps_the_recording_size():
    frame = np.full((1920, 1080, 3), 40, dtype=np.uint8)
    lifted = _lift_dark_frame(frame)
    assert lifted.shape == frame.shape


def test_eight_k_review_picture_stays_at_display_size():
    from drs.ui.display import draw_overlays
    from drs.config import DRSConfig
    from drs.state import DRSState
    from drs.detectors.hybrid import HybridResult

    frame = np.full((7680, 4320, 3), 40, dtype=np.uint8)
    result = HybridResult(
        ball_x=0,
        ball_y=0,
        ball_source="none",
        ball_confidence=0.0,
        ball_overlay=None,
        batsman_contours=[],
        yolo_person=None,
        pitch_contours=[],
        frame_index=4,
        ball_frame_index=4,
        pad_frame_index=4,
        pitch_frame_index=4,
    )
    out = draw_overlays(frame, result, DRSState(), DRSConfig(), None)
    assert max(out.shape[:2]) == 1920
    assert out.shape[0] > out.shape[1]


class _FakeSource:
    def __init__(self, frames: int = 6):
        self.source_type = "usb"
        self.camera_name = "end_on"
        self.frame_index = 0
        self._left = frames
        self._opened = False

    def open(self) -> bool:
        self._opened = True
        return True

    def read(self):
        if self._left <= 0:
            time.sleep(0.01)
            return False, None
        self._left -= 1
        self.frame_index += 1
        frame = np.full((24, 32, 3), self.frame_index, dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self._opened = False


def test_live_grabber_keeps_frames_in_order():
    source = _FakeSource(frames=5)
    grabber = ThreadedFrameGrabber(source, queue_size=8)
    assert grabber.start()
    seen = []
    deadline = time.time() + 2.0
    while len(seen) < 5 and time.time() < deadline:
        packet = grabber.read_next(timeout=0.2)
        if packet is None:
            continue
        seen.append(int(packet.frame[0, 0, 0]))
    grabber.stop()
    assert seen == [1, 2, 3, 4, 5]


def test_live_packet_carries_its_own_index():
    packet = FramePacket(frame=object(), timestamp=1.0, frame_index=9, camera_name="end_on")
    assert packet.frame_index == 9
