"""Dual-camera ingest helpers and display composition."""

from __future__ import annotations

import cv2
import numpy as np

from drs.ui.display import match_panel_height

END_ON_PANEL_LABEL = "End-on (line)"
LEG_SIDE_PANEL_LABEL = "Leg-side (height)"


def compose_dual_panels(
    end_on: np.ndarray,
    leg_side: np.ndarray,
    *,
    sync_ok: bool = True,
    sync_ms: float | None = None,
) -> np.ndarray:
    """Horizontal split: end-on (line) | leg side (height)."""
    h = max(end_on.shape[0], leg_side.shape[0])
    left = match_panel_height(end_on, h)
    right = match_panel_height(leg_side, h)
    gap = 4
    bar_h = 28
    total_w = left.shape[1] + gap + right.shape[1]
    canvas = np.zeros((h + bar_h, total_w, 3), dtype=np.uint8)
    canvas[:] = (24, 24, 24)

    sync_color = (0, 200, 0) if sync_ok else (0, 0, 220)
    sync_label = "SYNC OK" if sync_ok else "SYNC LOST"
    if sync_ms is not None:
        sync_label += f" ({sync_ms:.0f}ms)"
    sync_size = cv2.getTextSize(sync_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    sync_x = max(8, (total_w - sync_size[0]) // 2)
    cv2.putText(canvas, sync_label, (sync_x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, sync_color, 1)

    cv2.putText(
        canvas, END_ON_PANEL_LABEL,
        (8, bar_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
    )
    cv2.putText(
        canvas, LEG_SIDE_PANEL_LABEL,
        (left.shape[1] + gap + 8, bar_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
    )

    canvas[bar_h : bar_h + h, 0 : left.shape[1]] = left
    canvas[bar_h : bar_h + h, left.shape[1] + gap : left.shape[1] + gap + right.shape[1]] = right
    cv2.line(
        canvas,
        (left.shape[1] + gap // 2, bar_h),
        (left.shape[1] + gap // 2, bar_h + h),
        (80, 80, 80),
        1,
    )
    return canvas
