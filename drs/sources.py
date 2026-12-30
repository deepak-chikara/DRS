"""Video input sources: file, USB webcam, and RTSP streams."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Iterator

import cv2

# Replay clips and the review picture are stored and shown at this long side.
# Detection still reads the recording's own pixels.
MAX_FRAME_LONG_SIDE = 1920


def limit_frame_size(frame, max_long_side: int = MAX_FRAME_LONG_SIDE):
    """Downscale a frame so its longest side is at most ``max_long_side`` pixels."""
    if frame is None:
        return frame
    h, w = frame.shape[:2]
    long_side = max(h, w)
    if long_side <= max_long_side:
        return frame
    scale = max_long_side / long_side
    return cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def frame_for_archive(frame):
    """A smaller copy for the replay buffer. Playback itself is not resized."""
    if frame is None:
        return None
    limited = limit_frame_size(frame)
    if limited is frame:
        return frame.copy()
    return limited


@dataclass
class FramePacket:
    frame: object  # numpy ndarray
    timestamp: float
    frame_index: int
    camera_name: str
    archive_frame: object | None = None


class VideoSource:
    """Unified OpenCV video capture for file, USB, or RTSP."""

    def __init__(self, source_type: str, source: str | int, camera_name: str = "primary"):
        self.source_type = source_type
        self.source = source
        self.camera_name = camera_name
        self._cap: cv2.VideoCapture | None = None
        self._frame_index = 0
        self._cached_frame_count: int | None = None

    def open(self) -> bool:
        if self.source_type == "usb":
            self._cap = cv2.VideoCapture(int(self.source))
        elif self.source_type == "rtsp":
            self._cap = cv2.VideoCapture(str(self.source))
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            path = str(self.source)
            self._cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(path)

        return self._cap is not None and self._cap.isOpened()

    def probe(self) -> bool:
        """Read one frame to verify the source decodes; rewind file sources to start."""
        if self._cap is None:
            return False
        ret, frame = self.read()
        if not ret or frame is None:
            return False
        if self.source_type == "file":
            self.seek(0)
        return True

    def read(self) -> tuple[bool, object | None]:
        if self._cap is None:
            return False, None
        ret, frame = self._cap.read()
        if ret:
            self._frame_index += 1
        return ret, frame

    @property
    def frame_index(self) -> int:
        return self._frame_index

    def _count_frames(self) -> int:
        """Count decodable frames when container metadata is unreliable."""
        if self._cap is None:
            return 0
        pos = self._frame_index
        count = 0
        while True:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                break
            count += 1
        self.seek(pos)
        return count

    def _estimate_frame_count(self) -> int:
        if self._cap is None:
            return 0
        reported = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = self.fps
        if fps > 0:
            duration_sec = float(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) / fps
            if duration_sec <= 0:
                # Some containers expose length via frame index at end.
                pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
                if pos_ms > 0:
                    duration_sec = pos_ms / 1000.0
            estimated = int(duration_sec * fps) if duration_sec > 0 else 0
        else:
            estimated = 0
        return max(reported, estimated, 0)

    @property
    def total_frames(self) -> int:
        if self._cap is None:
            return 0
        if self._cached_frame_count is not None:
            return self._cached_frame_count
        reported = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        estimated = self._estimate_frame_count()
        if self.source_type == "file" and (reported <= 1 or estimated > reported):
            counted = self._count_frames()
            self._cached_frame_count = max(reported, estimated, counted, 1)
        else:
            self._cached_frame_count = max(reported, estimated, 1)
        return self._cached_frame_count

    @property
    def fps(self) -> float:
        if self._cap is None:
            return 30.0
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        return fps if fps and fps > 0 else 30.0

    def seek(self, frame_pos: int) -> None:
        if self._cap is not None and self.source_type == "file":
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_pos)
            self._frame_index = frame_pos

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def packets(self) -> Iterator[FramePacket]:
        while True:
            ret, frame = self.read()
            if not ret or frame is None:
                break
            yield FramePacket(
                frame=frame,
                timestamp=time.time(),
                frame_index=self._frame_index,
                camera_name=self.camera_name,
            )


class ThreadedFrameGrabber:
    """Background thread that queues frames in order for live review."""

    def __init__(self, source: VideoSource, queue_size: int = 48):
        self.source = source
        self._queue: queue.Queue[FramePacket | None] = queue.Queue(maxsize=max(2, queue_size))
        self._thread: threading.Thread | None = None
        self._running = False
        self._last_packet: FramePacket | None = None

    def start(self) -> bool:
        if not self.source.open():
            return False
        self._running = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()
        return True

    def _grab_loop(self) -> None:
        while self._running:
            ret, frame = self.source.read()
            if not ret or frame is None:
                if self.source.source_type == "file":
                    self._queue.put(None)
                    break
                time.sleep(0.01)
                continue

            packet = FramePacket(
                frame=frame,
                timestamp=time.time(),
                frame_index=self.source.frame_index,
                camera_name=self.source.camera_name,
            )
            # Keep every captured frame. Dropping here would skip a contact frame
            # and desynchronise the ball path from pad and pitch.
            while self._running:
                try:
                    self._queue.put(packet, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def read_next(self, timeout: float = 1.0) -> FramePacket | None:
        """Take the oldest queued frame so live review stays in capture order."""
        try:
            packet = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        if packet is None:
            return None
        self._last_packet = packet
        return packet

    def read_latest(self, timeout: float = 1.0) -> FramePacket | None:
        """Newest frame, for calibration preview only. Playback uses read_next."""
        packet = self.read_next(timeout=timeout)
        if packet is None:
            return self._last_packet
        while True:
            try:
                newer = self._queue.get_nowait()
            except queue.Empty:
                break
            if newer is None:
                return None
            packet = newer
            self._last_packet = newer
        return packet

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.source.release()


class FilePrefetcher:
    """Decode the next file frames in order while the current frame is processed."""

    def __init__(self, source: VideoSource, queue_size: int = 3):
        self.source = source
        self._queue: queue.Queue[FramePacket | None] = queue.Queue(maxsize=max(2, queue_size))
        self._thread: threading.Thread | None = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        while self._running:
            ret, frame = self.source.read()
            if not ret or frame is None:
                packet = None
            else:
                packet = FramePacket(
                    frame=frame,
                    timestamp=time.time(),
                    frame_index=self.source.frame_index,
                    camera_name=self.source.camera_name,
                    archive_frame=frame_for_archive(frame),
                )
            while self._running:
                try:
                    self._queue.put(packet, timeout=0.05)
                    break
                except queue.Full:
                    continue
            if packet is None:
                break

    def read_next(self, timeout: float = 2.0) -> FramePacket | None:
        try:
            packet = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        return packet

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
