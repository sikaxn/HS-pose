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

The tracker uses the repository's `yolov8n-pose.pt` weight. It loads only after you enable **AI tracking** in the toolbar.

To try four simulated cameras without camera hardware or camera network traffic:

```powershell
.\.venv\Scripts\python.exe visca_app.py --demo
```

Demo settings use a temporary profile, so your camera addresses and controller mappings remain untouched.

Demo mode includes simulated people for target selection and tracking without a model or camera network traffic.

## Use

1. Configure up to **four cameras** with an IPv4 address, VISCA UDP port, and RTSP preview URL. The default VISCA port is **52381**. On first launch, the controller imports the matching VISCA address and RTSP URL from the existing `config.json`. New cameras suggest `rtsp://<camera-ip>:554/live/av0`; edit the path if needed. The local profile already includes `10.0.0.181` and `10.0.0.177`.
2. All four preview tiles remain live. The **blue border** marks the camera controlled by the joystick and manual buttons. Click a preview, select it in the list, or use **Ctrl+1** through **Ctrl+4**. Each tile shows its preview FPS and camera reported **AF ON / AF OFF** and **IRIS AUTO / IRIS MANUAL** states. **IRIS ?** means the camera did not report a usable exposure mode, or it reported Bright mode, which does not unambiguously identify iris control.
3. Select a USB joystick. Open **Map controller…** to assign axes and buttons. Each row has a **Learn** button. For an analog axis, click Learn and move in the requested direction; the app detects both the axis and its polarity. Every analog axis also has an **Invert** checkbox. For a button, Learn captures the next new press. Use **Off** for an unassigned control. The mapping window stops the selected camera while it captures inputs; other cameras already moving continue.
4. Switching cameras leaves the previous camera moving. A small, deliberate pan, tilt, or zoom change takes control of the selected camera from the stick's position at selection; a stationary stick leaves existing motion alone. Moving the stick to neutral stops the selected camera's prior motion. Each moving preview shows **MOVING**. Map separate joystick buttons for **Stop selected**, **Stop camera 1–4**, and **Stop all**. On screen, **STOP CAM** and **Ctrl+Space** stop the selected camera, each tile's **■** stops that camera, and **STOP ALL** stops every camera. A joystick disconnect stops motion owned by that joystick, including deselected cameras. Closing the app stops software controlled cameras.

The toolbar's **Hand over to keypad** action stops all software motion and prevents new software PTZ commands. **Reclaim software control** restores commands after the joystick returns to neutral. The external keypad must operate independently of HS-pose; actual handover behavior still needs validation with camera hardware.

The toolbar's **View** menu can hide buttons, hide the camera sidebar, and show or hide empty camera slots. Unconfigured slots start hidden. These view choices are saved in the local profile. **Map controller** stays on the toolbar, and the active camera appears in the status bar when the sidebar and controls are hidden. With two cameras, the previews rearrange to use the available width and height.

### SimTask FarmStick X defaults

The app recognizes this stick and maps the mini-stick vertical axis to zoom and the main Z twist to PTZ speed. Centered Z uses the speed values shown in the main window. The orange wheel's up/down signals differ between **Drive** and **Work** modes: either mode moves an orange pending selection, and pressing the wheel inward confirms it. The selected camera remains in control until confirmation.

| Physical control | Action |
| --- | --- |
| Trigger | Switch the selected camera to program using the displayed CUT / TRANS mode |
| Mini-stick up/down | Zoom in/out |
| Mini-stick press (button 26) | Full wide zoom |
| Z twist | PTZ speed |
| Orange wheel up/down | Queue previous/next camera in Drive or Work mode |
| Orange wheel press (button 25) | Confirm queued camera |
| Button 21 | Home |
| Button 19 | Toggle autofocus |
| Buttons 27 / 28 (Drive) or 34 / 35 (Work) | Iris close / open, with AF switched off first |
| Buttons 29 / 30 (Drive) or 36 / 37 (Work) | Focus near / far while held, with AF switched off first |

Iris adjustment switches exposure to manual and updates the iris badge immediately. Use **Auto exposure** in the main window to restore automatic exposure. The badge also refreshes from each camera's VISCA exposure mode inquiry. You can change any of these defaults in **Map controller…**, including invert for each analog axis.

Each preview reconnects automatically if its stream drops; its ↻ button retries immediately. Video decoding and AF/iris status inquiries run in background threads, and the window draws the newest frame without loading AI models. The on-screen controls work without a joystick. Hold a direction, zoom, or focus button to move; release it to stop while that camera remains selected. **Check selected camera** sends a VISCA power inquiry. The app saves cameras, RTSP URLs, and mappings to the ignored local `visca_cameras.json`, separately from the pose viewer's configuration. An RTSP password in that URL is stored as plain text.

The camera must support VISCA over IP on the configured UDP port and provide an RTSP stream for the preview.

## AI person tracking

1. Click **AI tracking**. The first load may take a few seconds; the toolbar shows loading, ready, or an error. Manual PTZ and previews continue while it loads.
2. Select a camera. Its preview shows numbered person boxes. Click a box or use **Previous person** and **Next person**; then press **Track selected**. The lock belongs to that camera, so selecting another camera does not release it.
3. Use **Release tracking**, a manual pan/tilt/zoom or focus move, a camera stop, **STOP ALL**, or hardware handover to release a lock. If a person disappears or a preview stalls, the affected camera stops. The tracker can resume when the same person is detected again; reconnecting a preview releases its old lock.

The **Map controller** window has learnable buttons for previous/next person, confirm tracking, and release tracking. The orange wheel's camera selection stays as configured unless you remap it. Each preview reports AI state and measured inference FPS. One model is shared across cameras; selected cameras are inferred, tracked program cameras get higher priority, and tracked background cameras continue at a lower rate. Off-air cameras without a target are not inferred until selected. Tracking speed is capped by the main PTZ speed controls; program cameras use gentler pan and tilt.

AI needs a person in the RTSP preview. Cameras without a preview still support manual VISCA control. Face identity matching and automatic target selection are not part of this integration.

## Bitfocus Companion

Open **Companion** in the toolbar, enable it, and set Companion's HTTP address (for example `http://127.0.0.1:8000`). Enter Companion variable references for **Program**, **Preview**, and **AUX / monitor**, such as `$(atem:pgm1_input_id)` or `$(custom:preview)`. In the **Shared source values** tab, enter the exact values that identify each camera. Comma-separated aliases allow several values per camera. If Companion exposes separate per-camera tally flags, use the **Per-camera tally flags** tab. Each Program, Preview, or Monitor flag has its own variable and accepted values, such as `$(vmix:input_3_mix_1_tally_program)` and `true, 1, on`. The preview badges show **PGM**, **PVW**, and **MON** when values match. Unknown or disconnected values clear the affected badges; camera control continues.

In the **Camera commands** tab, assign each camera's **Preview**, **Program direct cut**, and **Program transition** Companion buttons in `page/row/column` form. Select a camera and press the **trigger** or **TAKE** to put it on program. The **MODE: CUT / MODE: TRANS** button changes how the trigger and TAKE behave; map a physical mode button with **Map controller…** if desired. **TO PREVIEW** explicitly sends the selected camera to preview. In **single operator** mode, selecting a camera also presses its Preview button. In **split operator** mode, selection presses its AUX button instead. A blank location disables that route. Tally changes do not reassign the joystick. Companion can deliberately select a camera through the HS-pose HTTP API. This works with any switcher for which Companion exposes variables and actions. The integration uses [Companion's HTTP Remote Control](https://companion.free/user-guide/v5.1/remote-control/http-remote-control/) endpoints.

On this Windows setup, Companion page **17 (HS-Pose)** is configured for the two vMix inputs. The ignored local profile maps Camera 1 (`10.0.0.181`) to vMix input 3 and Camera 2 (`10.0.0.177`) to input 4, including their program and preview tally flags. The transition buttons use a 1000 ms Fade.

| Camera | Preview | Program cut | Program transition |
| --- | --- | --- | --- |
| Camera 1 / vMix input 3 | `17/0/1` | `17/1/1` | `17/2/1` |
| Camera 2 / vMix input 4 | `17/0/2` | `17/1/2` | `17/2/2` |

For a Companion button that selects a camera in HS-pose, enable the HS-pose HTTP API and configure a POST request to `/api/v1/cameras/select` with JSON body `{"camera_id":"YOUR_CAMERA_ID"}`. Companion's [generic HTTP module](https://github.com/bitfocus/companion-module-generic-http/blob/master/companion/HELP.md) can send it. Find camera IDs with `GET /api/v1/cameras`. Include the bearer token if the API is exposed on the LAN.

## HTTP API

Open **HTTP API** in the toolbar to enable the server. It starts disabled and listens only on `127.0.0.1` by default. To allow requests from a trusted LAN, choose `0.0.0.0` and generate a bearer token. The token is saved in the ignored local `visca_cameras.json` profile. API requests use the same camera command dispatcher as the GUI. Remote movement expires after 100–2000 ms unless renewed.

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

For a token protected API, add `-Headers @{Authorization='Bearer YOUR_TOKEN'}`. Motion values are from `-1` to `1`. Repeating a movement request before its duration expires keeps it moving. The API can select and confirm targets once the toolbar's AI tracking action has been enabled. The API itself does not load a model or require Companion to be installed.

## Run checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
