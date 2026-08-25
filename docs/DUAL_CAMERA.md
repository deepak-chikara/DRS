# Dual-camera LBW (end-on + leg side)

DRS Pro can run two cameras: **end-on** for line/corridor verdict and **leg side** for height assist on the side diagram.

## Camera roles

| Camera | Typical mount | DRS Pro role |
|--------|---------------|--------------|
| **end_on** | Behind bowler, TV-style | Ball line, pitching, pad region, OUT/NOT OUT corridor |
| **leg_side** | Leg umpire / square leg | Ball height vs stumps, post-pad trajectory hint |

## Recorded dual review

1. **File → Open Dual Review…** — pick end-on video, then leg-side video.
2. **Tools → Calibrate Dual Cameras…** — click four stump bases on one frame from each video.
3. Play the delivery. Line verdict comes from end-on; side diagram height from leg side.

CLI:

```powershell
python main.py --video-end-on end_on.mp4 --video-leg-side leg_side.mp4
```

## Live dual match

1. **File → Start Live Match…** — enable **Dual cameras**, set end-on and leg-side sources (USB index or `rtsp://…`).
2. Use **Sync tolerance 80–100 ms** for phone WiFi streams (dialog defaults to 80 when dual is enabled).
3. When prompted (or **Tools → Calibrate Dual Cameras…**), click four stump bases on **both** live views.
4. Split screen stays visible even if sync drifts; height fusion pauses when the badge shows **SYNC LOST**.
5. Match recording writes the **side-by-side composite** so DRS clips include both cameras.

### Ground day checklist (phones)

- [ ] Both phones and laptop on the **same Wi‑Fi**
- [ ] Android RTSP URL plays in VLC; iPhone stream/webcam visible on PC
- [ ] Live Match → Dual enabled → both sources set
- [ ] Dual stump calibration completed for this **Ground ID**
- [ ] Detection scale ≤ 0.35; sync ≥ 80 ms
- [ ] Confirm green **SYNC OK** most of the time during a practice delivery

## Calibration checklist

- [ ] Four stump bases clicked on **each** camera (striker off/leg, bowler off/leg)
- [ ] End-on view shows full corridor width at striker end
- [ ] Leg-side view shows stump height clearly (bases visible at both ends)
- [ ] Ground ID matches saved calibration JSON
- [ ] Do **not** use single-camera Calibrate during dual live — it routes to dual calibrate so leg_side is not wiped

## Config (`config/match.yaml`)

```yaml
dual_camera:
  enabled: true
  leg_side_video: videos/leg_side.mp4
  sync_max_diff_ms: 33

cameras:
  end_on:
    name: end_on
    type: usb
    source: 0
    enabled: true
  leg_side:
    name: leg_side
    type: usb
    source: 1
    enabled: true
```

## Expectations

- **Line verdict** (OUT / NOT OUT / REVIEW) uses end-on only.
- **Height** on the side panel is an **assist** — not an automatic OUT on height.
- **Post-pad path** (dashed orange on side diagram) is projected after pad impact — review only.
- This is club review assist, not ICC Hawk-Eye (no bat-pad, snick, or sub-mm tracking).

## Performance tips

- Use `detection_scale: 0.35` in Settings for live dual USB.
- Keep both cameras at 720p or lower if CPU is limited.
- Pre-sync recorded clips in your editor if frame counts differ.
