# VISCA Camera Control

This is a PyQt control desk for multiple VISCA-over-IP cameras. It uses the repository's existing UDP VISCA client and starts without importing or loading the AI pose or face models. AI tracking is optional and loads one shared pose model only when you turn it on.

## Start

From the repository directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-visca.txt
.\.venv\Scripts\python.exe visca_app.py
```

If you do not already have a virtual environment, create one first with `py -m venv .venv`. Manual control only needs `requirements-visca.txt`. For AI person tracking, install the optional dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
```

The tracker uses the repository's `yolov8n-pose.pt` weight. It loads only after you press **AI OFF** above the previews.

For low-latency preview on Windows, install the 64-bit MSVC [GStreamer runtime](https://gstreamer.freedesktop.org/download/) and [PyGObject](https://pygobject.gnome.org/getting_started.html) for the Python environment that runs the app. Every preview starts with GStreamer, whether AI tracking is off or on. The decoder preference is NVIDIA `nvh264dec`, then Direct3D 11 `d3d11h264dec`, then GStreamer's software decoder. You can check the NVIDIA decoder from this virtual environment with:

```powershell
.\.venv\Scripts\python.exe -c "import gi; gi.require_version('Gst', '1.0'); from gi.repository import Gst; Gst.init([]); print(Gst.version_string(), bool(Gst.ElementFactory.find('nvh264dec')))"
```

If the bindings or GStreamer decoders are unavailable, the app records `gstreamer_unavailable` in the preview log and uses OpenCV software decoding. This fallback is selected when the preview opens; turning AI tracking on or off does not change the decoder.

To try four simulated cameras without camera hardware or camera network traffic:

```powershell
.\.venv\Scripts\python.exe visca_app.py --demo
```

Demo settings use a temporary profile, so your camera addresses and controller mappings remain untouched.

Demo mode includes simulated people for target selection and tracking without a model or camera network traffic.

## Windows transfer package

Build the Windows 64-bit PyInstaller folder and ZIP from this repository's virtual environment:

```powershell
.\release_tools\build_windows.ps1
```

The ZIP is `dist\HS-Pose-Windows-x64.zip`. Extract the whole `HS-Pose` folder on the other Windows 11 PC and launch `HS-Pose.exe`. Keep its `_internal` folder beside the executable. The transfer build includes the pose weight and the CUDA-enabled PyTorch installed in the build environment. AI still loads only when **AI tracking** is enabled. A current NVIDIA driver is needed for CUDA inference. The 1650 PC also needs network access to the camera IPs and any configured Companion server. The current packaging recipe has not been updated or tested for the new GStreamer path, and this change has not been packaged; use the source app to test the GPU preview fix.

If `visca_cameras.json` exists at build time, the ZIP includes a starter copy with the camera addresses, controller mapping, and Companion button IDs. The release script clears the HTTP API token, disables that API, and removes RTSP URL credentials from the starter copy. On first run, the app imports this profile and then saves live settings under `%LOCALAPPDATA%\HS-Pose`; it creates `preview_diagnostics.log` only when logging is enabled. Check RTSP credentials and the Companion address on the destination PC. To package a different profile, update the local `visca_cameras.json` and rebuild.

## Use

1. Open **Options → Cameras** to configure up to **four cameras** with an IPv4 address, VISCA UDP port, and RTSP preview URL. The default VISCA port is **52381**. On first launch, the controller imports the matching VISCA address and RTSP URL from the existing `config.json`. New cameras suggest `rtsp://<camera-ip>:554/live/av0`; edit the path if needed. The local profile already includes `10.0.0.181` and `10.0.0.177`. Camera checking is also on this page.
2. All configured preview tiles remain live. Three cameras appear in one row. The **blue border** marks the camera controlled by the joystick and manual buttons. Click a preview or use **Ctrl+1** through **Ctrl+4**. Large active, motion, tally, AF, iris/gain, preview FPS, and AI status indicators sit below each video. **IRIS ? / GAIN ?** means the camera did not report a usable exposure mode, or it reported Bright mode, which does not unambiguously identify iris or gain control.
3. Select a USB joystick. Open **Options** to assign axes, up to five physical buttons per action, and keyboard shortcuts. Button slots display the physical button number starting at **1**; **Off** leaves a slot unassigned. For an analog axis, click Learn and move in the requested direction; the app detects the axis and polarity. Every analog axis has an **Invert** option. The Movement page also accepts button alternatives for pan, tilt, zoom, and fast/slow PTZ speed. Button Learn captures the next new press. Options stops the selected camera while it captures inputs; other cameras already moving continue.
4. Switching cameras leaves the previous camera moving. If the joystick is outside its mapped deadzone when you select a camera, **CENTER JOYSTICK · PTZ PROTECTED** appears above the previews and below the selected video. Center the stick, then move it again to take control. Centering alone does not stop existing motion. Each moving preview shows **MOVING**. Map separate joystick buttons for **Stop selected**, **Stop camera 1–4**, and **Stop all**. On screen, **STOP CAM** and **Ctrl+Space** stop the selected camera, each tile's **■** stops that camera, and **STOP ALL** stops every camera. A joystick disconnect stops motion owned by that joystick, including deselected cameras. Closing the app stops software controlled cameras.

The **KEYPAD OFF / KEYPAD ON** button above the previews hands control to the external keypad or reclaims software control. Handover stops all software motion. After reclaiming, the joystick must return to neutral before it can move a camera. The external keypad must operate independently of HS-pose; actual handover behavior still needs validation with camera hardware.

The **View** menu and **Options → Display** can hide the right control palette and show or hide empty camera slots. Unconfigured slots start hidden. The main desk uses a fixed dark theme independent of Windows appearance. The active camera appears in the status bar even when the palette is hidden. With two cameras, the previews rearrange to use the available width and height.

### Presets and Home

In **Options → Preset numbers**, choose the VISCA preset represented by A, B, C, and D for each camera. The **Presets** controller mapping page assigns up to five buttons to each slot, plus **Save** and **Clear**. Press A–D on the controller to recall the selected camera's preset.

To save or clear from the controller, press **Save** or **Clear**, then hold the chosen A–D button for **three seconds** and release it. A countdown appears in the right control palette. Releasing early does nothing and leaves the operation armed for another try. Press the same Save or Clear button again to cancel. The on-screen **SAVE** and **CLEAR** buttons also arm an operation; click an on-screen A–D button to complete it immediately. Selecting another camera or stopping motion cancels an armed operation.

The **Home button** setting chooses between sending VISCA Home and recalling a numbered preset. The preset numbers shown in Options are 1–100; the camera may support a smaller range.

### SimTask FarmStick X defaults

The app recognizes this stick and maps the mini-stick vertical axis to zoom and the main Z twist to PTZ speed. Centered Z uses the speed values shown in the main window. The thumb wheel reports different direction buttons in Drive and Work modes. Drive mode selects an AI target; Work mode adjusts gain. Button 25 is the same wheel press in both modes, and the physical MODE key is not reported as a numbered button. Move the wheel once after connecting or changing hardware mode before pressing it so the desk knows which action to run.

| Physical control | Action |
| --- | --- |
| Trigger | Switch the selected camera to program using the displayed CUT / TRANS mode |
| Mini-stick up/down | Zoom in/out |
| Mini-stick press (button 26) | Full wide zoom |
| Z twist | PTZ speed |
| Drive wheel up/down (buttons 32 / 33) | Next / previous AI target |
| Drive wheel press (button 25) | Confirm or release the selected AI target |
| Work wheel up/down (buttons 38 / 39) | Gain up/down one VISCA step |
| Work wheel press (button 25) | Run the configured ONE TOUCH action |
| Button 21 | Home |
| Button 19 | Toggle autofocus |
| Buttons 27 / 28 or 34 / 35 | Cycle previous / next white balance mode |
| Buttons 29 / 30 or 36 / 37 | Focus near / far while held, with AF switched off first |

Gain steps switch exposure to manual and leave autofocus alone. The combined **IRIS / WB / GAIN** badge shows the states reported by each camera. The white balance controls cycle Auto, Indoor, Outdoor, One Push, ATW, and Manual; cameras may support a subset. **ONE TOUCH** defaults to full auto exposure for iris and gain plus a one push white balance measurement. In **Options → One touch**, choose these actions independently and optionally turn autofocus on. Manual iris commands remain assignable in **Options → Lens**. You can also change button and analog axis assignments in **Options**.

Each preview reconnects automatically if its stream drops; its ↻ button retries immediately. Video decoding and AF, exposure, and white balance status inquiries run in background threads, and the window draws the newest frame without loading AI models. The on-screen controls work without a joystick. Hold a direction, zoom, or focus button to move; release it to stop while that camera remains selected. **Options → Cameras → Check selected camera** sends a VISCA power inquiry. The app saves cameras, RTSP URLs, and mappings to the ignored local `visca_cameras.json`, separately from the pose viewer's configuration. An RTSP password in that URL is stored as plain text.

On Windows, previews open through GStreamer from startup. It tries NVIDIA and Direct3D 11 hardware decoders before its software decoder. If GStreamer is missing, OpenCV software decoding is used. Turning AI tracking on or off only changes which frames reach the pose model; it does not reconnect or change the preview decoder. The GStreamer path avoids the corrupt frames seen with OpenCV's D3D11 decoder during fast camera motion and CUDA inference. The preview status shows **GPU GStreamer**, **CPU GStreamer**, or **CPU** beside FPS. GStreamer prefers RTSP over TCP and uses a one-frame sink that drops stale frames. OpenCV fallback also uses TCP with low buffering by default; an existing `OPENCV_FFMPEG_CAPTURE_OPTIONS` environment variable overrides its defaults. AI receives a separate, rate-limited 640×360 frame from the selected or tracked cameras.

Preview logging is **off by default**. Press **LOG OFF** on the main toolbar to turn it on, or use **Options → Display**. The switch takes effect while previews remain connected. If the preview shows block corruption or vertical streaks, turn logging on, then press **Ctrl+Shift+G**, choose **View → Mark preview glitch**, or use a mapped joystick button. The app saves recent decoded frames and a screenshot of each preview in `preview_diagnostics/`, plus a timestamped marker in `preview_diagnostics.log` beside `visca_cameras.json`. While enabled, the log also records the decoder, source and displayed FPS, stalls, timestamp gaps, pipeline lag, and reconnects every five seconds. Use **View → Open preview log** to open an existing log. RTSP passwords are not written to it.

For a repeatable local test with the first two configured cameras, run `python -m tools.live_preview_probe --move` from the repository's virtual environment. It enables AI, briefly pans each camera in both directions, and saves logs and images under `%LOCALAPPDATA%\HS-Pose\live_probe_*`. Omit `--move` to test without camera motion.

The camera must support VISCA over IP on the configured UDP port and provide an RTSP stream for the preview.

## AI person tracking

1. Press **AI OFF** above the previews. The first load may take a few seconds; the button shows loading, ready, or an error with a visible color. Manual PTZ and previews continue while it loads. In **Options → Tracking**, **Load AI 10 seconds after startup** enables an optional delayed start on the next launch; it is off by default. A manual AI toggle cancels any pending delayed start.
2. Select a camera. Its preview shows numbered person boxes. Click a box or use **Previous person** and **Next person**; then press **Track selected**. Pressing **Track selected** again releases that person. The lock belongs to that camera, so selecting another camera does not release it.
3. If the joystick is off center when AI is enabled, center it before using stick PTZ again. Turning AI off immediately removes this AI engagement guard. Moving the joystick or holding a mapped keyboard direction temporarily pauses AI PTZ on the selected camera without forgetting its person. When the controls are released, the camera stops manual motion; after 250 ms at neutral, tracking resumes on the same pose ID if it is visible. If that ID is gone, it waits for the person; with **Use face** enabled and a learned face, it can reacquire a new pose ID for that person. Resuming rebases the framing anchor at the person's current location. **Release tracking**, a camera stop, **STOP ALL**, or hardware handover cancels the lock. If a person disappears or a preview stalls during AI control, the affected camera stops. Reconnecting a preview releases its old lock.

The **Tracking** page in Options and the on-screen tracking controls provide **Use face**, **Use zoom**, **Anchor** (head, half body, full body), **Sensitivity**, **Show skeleton**, and **Reset face**. Face matching uses the existing optional InsightFace and ONNX Runtime dependencies listed in `requirement.txt`; its model loads only when face matching is enabled and a person is selected. The preview label reports whether a face has been learned or whether the backend is unavailable. Options also has assignable joystick buttons and keyboard shortcuts for previous/next person, confirm tracking, and release tracking. Each preview reports AI state and measured inference FPS. One pose model is shared across cameras; selected cameras are inferred, tracked program cameras get higher priority, and tracked background cameras continue at a lower rate. Off-air cameras without a target are not inferred until selected. Tracking speed is capped by the main PTZ speed controls; program cameras use gentler pan and tilt.

AI needs a person in the RTSP preview. Cameras without a preview still support manual VISCA control. Face matching can recover an operator-selected target; the app does not choose a person to track automatically.

### Why the older viewer can feel faster

`app.py` opens one GStreamer camera and displays frames after its inference pass. The camera desk decodes and paints every configured preview continuously, while a separate shared pose worker analyzes the selected or tracked streams. Two 1080p60 previews require far more frame copies, resizing, and Qt painting than one viewer stream. The camera desk also polls joystick, camera status, and Companion. Its preview FPS and AI inference FPS are different measurements: a preview near 60 FPS can still have tracking near 8 FPS. The pose model on this Windows PC runs on CUDA; the main difference is concurrent video and UI work. Enabling face recognition adds a separate CPU inference step when learning or reacquiring a face.

## Bitfocus Companion

Open **Options → Companion**, enable it, and set Companion's HTTP address (for example `http://127.0.0.1:8000`). Enter Companion variable references for **Program**, **Preview**, and **AUX / monitor**, such as `$(atem:pgm1_input_id)` or `$(custom:preview)`. In the **Shared source values** tab, enter the exact values that identify each camera. Comma-separated aliases allow several values per camera. If Companion exposes separate per-camera tally flags, use the **Per-camera tally flags** tab. Each Program, Preview, or Monitor flag has its own variable and accepted values, such as `$(vmix:input_3_mix_1_tally_program)` and `true, 1, on`. The preview badges show **PGM**, **PVW**, and **MON** when values match. Unknown or disconnected values clear the affected badges; camera control continues.

In the **Camera commands** tab, assign each camera's **Preview**, **Program direct cut**, and **Program transition** Companion buttons in `page/row/column` form. Select a camera and press the **trigger** or **TAKE** to put it on program. The **MODE: CUT / MODE: TRANS** button changes how the trigger and TAKE behave; assign a physical mode button in **Options** if desired. **PREVIEW** explicitly sends the selected camera to preview. In **single operator** mode, selecting a camera also presses its Preview button. In **split operator** mode, selection presses its AUX button instead. A blank location disables that route. Tally changes do not reassign the joystick. Companion can deliberately select a camera through the HS-pose HTTP API. This works with any switcher for which Companion exposes variables and actions. The integration uses [Companion's HTTP Remote Control](https://companion.free/user-guide/v5.1/remote-control/http-remote-control/) endpoints.

The **Controller buttons** tab maps any physical joystick button to a Companion `page/row/column` button. Add a row, enter its physical button number or use **Learn**, and enter the Companion location. The mapping fires once on a button press, including when the same button also has an HS-pose camera action. A held button at controller connection does not fire until it is released and pressed again. Mappings apply only while Companion integration is enabled.

On this Windows setup, Companion page **17 (HS-Pose)** is configured for the two vMix inputs. The ignored local profile maps Camera 1 (`10.0.0.181`) to vMix input 3 and Camera 2 (`10.0.0.177`) to input 4, including their program and preview tally flags. The transition buttons use a 1000 ms Fade.

| Camera | Preview | Program cut | Program transition |
| --- | --- | --- | --- |
| Camera 1 / vMix input 3 | `17/0/1` | `17/1/1` | `17/2/1` |
| Camera 2 / vMix input 4 | `17/0/2` | `17/1/2` | `17/2/2` |

For a Companion button that selects a camera in HS-pose, enable the HS-pose HTTP API and configure a POST request to `/api/v1/cameras/select` with JSON body `{"camera_id":"YOUR_CAMERA_ID"}`. Companion's [generic HTTP module](https://github.com/bitfocus/companion-module-generic-http/blob/master/companion/HELP.md) can send it. Find camera IDs with `GET /api/v1/cameras`. Include the bearer token if the API is exposed on the LAN.

## HTTP API

Open **Options → HTTP API** to enable the server. It starts disabled and listens only on `127.0.0.1` by default. To allow requests from a trusted LAN, choose `0.0.0.0` and generate a bearer token. The token is saved in the ignored local `visca_cameras.json` profile. API requests use the same camera command dispatcher as the GUI. Remote movement expires after 100–2000 ms unless renewed.

The first endpoints are:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/v1/status` | Selected camera, authority, motion state |
| GET | `/api/v1/cameras` | Camera list and motion ownership |
| GET | `/api/v1/cameras/selected` | Selected camera ID |
| POST | `/api/v1/cameras/select` | Select by stable camera ID |
| POST | `/api/v1/cameras/{id}/move` | Pan, tilt, zoom, duration |
| POST | `/api/v1/cameras/{id}/stop` | Stop one camera |
| POST | `/api/v1/cameras/stop-all` | Stop all cameras |
| POST | `/api/v1/cameras/{id}/focus` | Near, far, or stop |
| POST | `/api/v1/cameras/{id}/home` | Move home |
| POST | `/api/v1/cameras/{id}/autofocus` | Set autofocus |
| GET, PUT | `/api/v1/control-authority` | Inspect, hand over, or reclaim control |
| GET | `/api/v1/tracking` | AI model state, candidates, locks, inference FPS |
| GET | `/api/v1/production` | Companion connection, values, and tally matches |
| GET | `/api/v1/cameras/{id}/targets` | Candidate list and selected person |
| POST | `/api/v1/cameras/{id}/targets/next` or `/previous` | Cycle person selection |
| POST | `/api/v1/cameras/{id}/tracking/confirm` or `/release` | Lock or release tracking |

For example, with the API enabled on its default port:

```powershell
Invoke-RestMethod http://127.0.0.1:8765/api/v1/status
$cameraId = (Invoke-RestMethod http://127.0.0.1:8765/api/v1/cameras)[0].id
Invoke-RestMethod "http://127.0.0.1:8765/api/v1/cameras/$cameraId/move" -Method Post -ContentType 'application/json' -Body '{"pan":0.4,"tilt":0,"zoom":0,"duration_ms":300}'
```

For a token protected API, add `-Headers @{Authorization='Bearer YOUR_TOKEN'}`. Motion values are from `-1` to `1`. Repeating a movement request before its duration expires keeps it moving. The API can select and confirm targets once **AI** has been enabled above the previews. The API itself does not load a model or require Companion to be installed.

## Run checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
