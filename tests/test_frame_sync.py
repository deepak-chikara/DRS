"""Tests for live dual frame synchronizer."""

from drs.sources import FramePacket
from drs.sync.frame_sync import FrameSynchronizer


def _pkt(name: str, ts: float, idx: int = 0) -> FramePacket:
    return FramePacket(frame=object(), timestamp=ts, frame_index=idx, camera_name=name)


def test_sync_keeps_secondary_when_out_of_tolerance():
    sync = FrameSynchronizer(max_diff_ms=33)
    primary = _pkt("end_on", 1.0)
    secondary = _pkt("leg_side", 1.10)  # 100 ms late
    result = sync.sync(primary, secondary)
    assert result.secondary is not None
    assert result.synced is False
    assert result.sync_delta_ms is not None
    assert result.sync_delta_ms >= 99


def test_sync_marks_ok_within_tolerance():
    sync = FrameSynchronizer(max_diff_ms=80)
    primary = _pkt("end_on", 1.0)
    secondary = _pkt("leg_side", 1.05)  # 50 ms
    result = sync.sync(primary, secondary)
    assert result.secondary is not None
    assert result.synced is True
