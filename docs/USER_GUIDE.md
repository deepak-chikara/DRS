# DRS — User Guide

Decision Review System for club cricket. Open a recorded clip or a live camera, pause on a delivery, and inspect ball flight, pad and bat boxes, and the stump corridor.

---

## 1. Setup (one time)

### Requirements
- Windows 10/11
- Python 3.11, 3.12, 3.13, or 3.14 for developer installs
- A cricket video file (`.mp4`) or USB webcam

### Install

```powershell
cd DRS
.\tools\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
```

Open a video from **File → Open Video**, or pass the path with `--video`.

---

## 2. Quick start — DRS Pro desktop app

```powershell
python main.py
```

This launches the **DRS Pro** Qt desktop application with:

- Menu bar (File, Tools, Help)
- Video panel, with the verdict banner above the picture
- Timeline slider and transport controls
- Pitch diagram on the right and AI Review along the bottom, each with its own space
- Setup wizard on first run (calibrate stumps per ground)

### Open a video

**File → Open Video** or use the toolbar. Supported: `.mp4`, `.avi`, `.mov`.

A recorded clip opens **paused on the first usable frame**. The status bar says so. If this ground has no stump calibration, DRS asks to calibrate from that frame before the first delivery is judged. Press **Space** to play, or **R** to restart.

### Dual-camera review (end-on + leg side)

**File → Open Dual Review…** — select end-on video (line/corridor) then leg-side video (height).

1. **Tools → Calibrate Dual Cameras…** — click four stump bases on the frame currently on screen from each video.
2. The dual view marks the left half as End-on (line) and the right half as Leg-side (height). End-on drives OUT/NOT OUT; leg side drives the side elevation diagram (height assist only).
3. See [DUAL_CAMERA.md](DUAL_CAMERA.md) for mounting, sync, and live dual USB setup.

```powershell
python main.py --video-end-on end_on.mp4 --video-leg-side leg_side.mp4
```

### Legacy OpenCV UI (developers)

```powershell
python main.py --legacy-opencv
```

### Command-line video path

```powershell
python main.py --video path\to\clip.mp4
```

### How it works
1. A recorded clip stays paused until you press **Space**.
2. The tracker follows a small ball only after a short, fast **ball flight**. A blob that never flies is not treated as the ball. After lock, the same path is held through the pitch and toward the batsman.
3. Yellow perspective lines are the stump corridor. They stay **fixed** once set.
4. A magenta **Pad** box and an orange **Bat** box mark the batsman. Contact is labelled **Pad contact**, **Bat contact**, or **Contact?** when bat or pad is unclear.
5. Pad contact inside the corridor is **OUT**. Pad contact outside is **NOT OUT**. Bat before pad is **NOT OUT**. If bat or pad contact is not clear enough to decide, the verdict is **REVIEW**.
6. The verdict banner sits **above** the picture and shows the verdict, confidence, and reason. The same reason also appears in the status bar.
7. Frame numbers are **0-based**. The timeline and the overlay both show `Frame N` or `Frame N/last`.
8. Press **Space** to pause. Step with **<** / **>** or **J** / **K** for one frame, and **<<** / **>>** or **A** / **D** for five frames. Drag the timeline slider to preview the frame before you release it.

**Important:** DRS assists club review. It is not an official umpire decision. See Help → About.

### Live match (no YAML editing)

**File → Start Live Match** opens a setup dialog: ground ID, USB/RTSP camera, detection mode, buffer, and clip settings. After starting, use **Tools → Calibrate Stumps** on the live camera frame.

### Calibrate stump lines (do once per ground)

When you move the camera to a new ground, calibrate the stump corridor from the frame currently on screen:

**Tools → Calibrate Stumps…** or the **Calibrate** toolbar button.

The calibration window shows the next stump name and the click order: **striker off**, **striker leg**, **bowler off**, **bowler leg**.  
Saved under the user calibration folder for that ground. After the save, the current clip reloads so the new corridor is used immediately.

Command-line option:

```powershell
python main.py --calibrate --ground-id riverside
python main.py --calibrate --ground-id riverside --continue-after-calibrate
```

Without calibration, a suspected pad contact stays **REVIEW** until the corridor is set.

---

## 3. Controls

The Qt app lists transport buttons under the video: a **Play** / **Pause** toggle, **<**, **<<**, **>>**, **>**, and **Restart**. The toggle shows **Play** while paused and **Pause** while playing. A short overlay key under the picture lists the current marks: magenta Pad box, orange Bat box, cyan ball ring, pitch label, impact label, and ball trail. The timeline shows the 0-based frame number. The status bar keeps a speed readout: processing FPS, source FPS, and whether playback is behind.

| Control | Action |
|---------|--------|
| **Play** / **Pause** toggle, or **Space** | Play or pause. The button shows the current action |
| **<** or **J** | Back 1 frame |
| **>** or **K** | Forward 1 frame |
| **<<** or **A** | Back 5 frames |
| **>>** or **D** | Forward 5 frames |
| Timeline slider | Preview the frame while dragging, then seek |
| **Home** | Jump to start of video |
| **End** | Jump to end of video |
| **Restart** or **R** | Restart from the beginning |
| **B** | Scrub the recent memory buffer. The timeline shows **Buffer mode — press Esc to leave** |
| **Esc** | Leave buffer scrub mode |
| **S** | Save a clip to `sessions/clips/` |
| **File → Exit** | Close the app |

**Typical DRS review workflow**
1. Open the clip. It starts paused on the first usable frame.
2. Calibrate stumps from that frame if this ground is not already calibrated.
3. Press **Space** and watch the ball flight, Pad box, and Bat box.
4. Pause on the contact frame. Step with **<** / **>** or **J** / **K** to the exact impact frame.
5. Read the banner: **OUT**, **NOT OUT**, or **REVIEW**, plus the reason.
6. If AI Review is enabled, pause on that contact frame or use **Tools → Analyze Delivery with AI**.
7. Press **S** to save the clip if you need it later.

Restart, seek, a new video, and leaving the contact frame clear the old verdict banner and AI result.

---

## 4. Configuration

Use **Tools → Settings** for ground, detection mode, and **Detection scale**. Recorded review uses the current ball-flight tracker.

`config/default.yaml` still holds the default file path, ground, buffer length, and detection scale. Camera settings (`cameras:`) are for **live mode** — see `config/match.yaml`.

```yaml
video: "lbw.mp4"
ground_id: "default"
calibration_file: ""

detection:
  mode: color             # recorded video

buffer_seconds: 30        # how much footage B (buffer) can scrub

performance:
  detection_scale: 0.35   # lower this in Settings if playback is behind
```

If playback is slow or the speed readout says **behind**, open **Tools → Settings** and lower **Detection scale**.

---

## 5. Live camera (club ground)

### Start a live match (Qt app — recommended)

1. Connect USB camera(s).
2. Run `python main.py` → **File → Start Live Match** (or `python main.py --live`).
3. Set the camera in the live setup dialog if needed. `config/match.yaml` can also set `source: 0`.

**What happens automatically:**

- **Full match recording** to `%LOCALAPPDATA%\DRS\matches\{ground}_{timestamp}.mp4`
- **Ring buffer** for instant DRS clips
- **Pitch diagram** panel (top-down ball path animation)
- Status bar shows `REC mm:ss — filename`

### DRS call during live play

When an LBW review is needed:

1. Press **F9** or toolbar **DRS Call** immediately when the ball is bowled.
2. DRS saves a clip: **12s before** + **8s after** the call (configurable in Settings).
3. A dialog offers to **open the clip** for frame-by-frame review (same as recorded video).
4. Session JSON is saved under `%LOCALAPPDATA%\DRS\sessions\drs_call_*.json`.

### Legacy OpenCV live mode

```powershell
python main.py --live --legacy-opencv
```

### Live config (`config/match.yaml`)

```yaml
buffer_seconds: 60
recording:
  enabled: true
  segment_minutes: 45
  width: 1280
clip:
  pre_roll_seconds: 12
  post_roll_seconds: 8
diagram:
  enabled: true
```

For two cameras, set `secondary.enabled: true` and the second camera index.

### Pitch diagram (animated fallback)

When live ball tracking is sparse, the **Pitch diagram** dock shows a top-down path:

| Points tracked | Display |
|----------------|---------|
| 5+ | Solid path + verdict assist |
| 2–4 | Dashed path + **REVIEW** |
| 0–1 | Message: use recorded clip |

Calibrate stumps per ground for best diagram accuracy.

### Export diagram from recorded video

```powershell
python tools/export_pitch_diagram.py --video path\to\clip.mp4 --output output/diagram.mp4
```

In the Qt app: open the video → **Tools → Export Diagram Video...** — saves an MP4 and updates the dock panel.

While a recorded video is open, the **Pitch diagram** dock animates with ball tracking.

---

## 6. What the overlays mean

| Overlay | Meaning |
|---------|---------|
| Yellow perspective lines | Stump corridor |
| Green contour | Detected pitch area |
| Magenta Pad box | Pad sighting |
| Orange Bat box | Bat sighting |
| Cyan ball ring | Current ball position after a locked flight |
| Pitch label | Ball pitch point |
| Impact label | Pad contact, Bat contact, or Contact? |
| Ball trail | Recent ball path |
| Motion label at the top of the picture | Current motion class |
| **LBW?** | Impact suspected before a verdict |
| **OUT** | Pad contact inside stump corridor |
| **NOT OUT** | Pad contact outside the corridor, or bat before pad |
| **REVIEW** | Bat or pad contact is unclear, the ball is missing, or the corridor is not set |
| Banner above the picture | Verdict, confidence, and reason |
| `Frame N/last` | 0-based frame number, same as the timeline. Present marks are listed beside it, such as `ball/pad` |

DRS **assists** review; it does not make automatic ICC umpire decisions.

---

## 7. Output files

| Location | Contents |
|----------|----------|
| `%LOCALAPPDATA%\DRS\matches\` | Full live match MP4 recordings |
| `%LOCALAPPDATA%\DRS\clips\` | DRS call clips (auto on F9) |
| `%LOCALAPPDATA%\DRS\sessions\` | DRS call session JSON |
| `sessions/clips/` | Manual clips saved with **S** |

---

## 8. Troubleshooting

| Problem | Fix |
|---------|-----|
| Video won't open | A dialog stops the review. Open another video with **File → Open Video** |
| A frame cannot be read, or detection fails on one frame | The status bar names the problem and the next action. Step, seek, or press **R**. Lower **Settings → Detection scale** if detection keeps failing |
| Playback slow or **behind** | **Tools → Settings → Detection scale** — lower the scale |
| Stump lines wrong | **Tools → Calibrate Stumps…** on the frame currently on screen |
| No OUT/NOT OUT shown | Pause on the contact frame; calibrate stumps; check the Pad and Bat boxes |
| No ball mark | The tracker waits for a short, fast flight. Step to the delivery and watch the cyan ring |
| REVIEW on contact | Bat or pad was unclear, the ball was missing, or the corridor was not set |
| `ModuleNotFoundError` | Run `.\tools\setup_windows.ps1` and activate `.\.venv\Scripts\Activate.ps1` |
| `numpy` tries to build from source | Use Python 3.11 through 3.14 so the pinned NumPy wheel installs; this set does not support Python 3.9 or 3.15 |
| Camera not found | Try `source: 0`, `1`, or `2` in the live setup dialog or `config/match.yaml` |
| AI Review offline | Set `XAI_API_KEY` for Grok, or start Ollama and pull `llama3.2` |

---

## 9. Project layout

```
DRS/
  main.py              ← start here
  config/
    default.yaml       ← video + detection settings
    match.yaml         ← live camera settings
  docs/
    USER_GUIDE.md      ← this file
  drs/                 ← application code
  requirements.txt
```

---

## 10. Building the Windows installer

For vendors distributing DRS Pro:

```powershell
pip install pyinstaller
pyinstaller build/drs.spec
```

Compile `build/installer.iss` with [Inno Setup 6](https://jrsoftware.org/isinfo.php).

Output: `dist/installer/DRS-Pro-Setup-1.0.0.exe`

Customer data lives in `%LOCALAPPDATA%\DRS` — not the install folder.

## 11. Advanced

**Different config file:**
```powershell
python main.py --config config\mysettings.yaml
```

**Hybrid / YOLO detection (live only, slower, needs ultralytics):**
Set in `config/match.yaml`:
```yaml
detection:
  mode: hybrid
```

**Requirements:** `opencv-python`, `numpy`, `cvzone`, `pyyaml`, `httpx`. Optional: `ultralytics` for live hybrid mode; Ollama or Grok for AI Review.

---

## 12. AI Review

DRS Pro includes an optional **AI Review** panel. Computer vision stays primary. AI explains the delivery and can recommend a verdict. The dock title shows the active provider: **Grok**, **Ollama**, or **Ollama (Grok fell back)** when the Grok key is missing or a Grok request falls back. The panel names the frame, contact kind, and whether the source is file playback or live.

### Setup

1. For Grok, set `XAI_API_KEY`. If that key is missing, DRS uses Ollama.
2. For Ollama, install from https://ollama.com and pull a model:

```powershell
ollama pull llama3.2
```

3. Ensure Ollama is running.

### Enable in DRS

1. **Tools → Settings** (or **Tools → AI Settings**)
2. Check **Enable AI Review panel**
3. Set the Ollama model if you are using Ollama
4. Click **Test Ollama** if you need the local model
5. Click **Save**

The **AI Review** dock title then shows the provider.

### How it works

- **Computer vision** produces OUT / NOT OUT / REVIEW from ball flight, pad and bat contact, and the stump corridor.
- **REVIEW** is used when bat or pad contact is not clear enough to decide, or when tracking or calibration is too weak.
- **AI Review** runs in the background. It receives structured delivery evidence and returns a recommended verdict with reasoning.
- On a recorded clip, AI does **not** start on every verdict flicker during playback. Pause on the contact frame, or press **Tools → Analyze Delivery with AI**.
- A new clip, restart, seek, or leaving that contact frame clears the previous AI result.
- AI may resolve **REVIEW → OUT/NOT OUT** when confidence is high; it does not silently override a confident CV OUT/NOT OUT that it disagrees with.

### File and live mode

- **Recorded clip:** pause on the contact frame, or use **Tools → Analyze Delivery with AI**.
- **Live mode:** AI can update during the match. After **DRS Call** (F9), AI review can run on the saved clip.

### Alternative free models

```powershell
ollama pull qwen2.5:3b
```

Set the Ollama model in Settings.
