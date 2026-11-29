# VISCA Camera Control

This is a lightweight PyQt control desk for multiple VISCA-over-IP cameras. It uses the repository's existing UDP VISCA client and starts without importing or loading the AI pose or face models.

## Start

From the repository directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-visca.txt
.\.venv\Scripts\python.exe visca_app.py
```

If you do not already have a virtual environment, create one first with `py -m venv .venv`. The controller only needs the packages in `requirements-visca.txt`; the larger pose viewer requirements are unnecessary for this app.

## Use

1. Configure up to **four cameras** with an IPv4 address, VISCA UDP port, and RTSP preview URL. The default VISCA port is **52381**. On first launch, the controller imports the matching VISCA address and RTSP URL from the existing `config.json`. New cameras suggest `rtsp://<camera-ip>:554/live/av0`; edit the path if needed. The local profile already includes `10.0.0.181` and `10.0.0.177`.
2. All four preview tiles remain live. The **blue border** marks the camera controlled by the joystick and manual buttons. Click a preview, select it in the list, or use **Ctrl+1** through **Ctrl+4**. Each tile shows its preview FPS and camera reported **AF ON / AF OFF** and **IRIS AUTO / IRIS MANUAL** states. **IRIS ?** means the camera did not report a usable exposure mode, or it reported Bright mode, which does not unambiguously identify iris control.
3. Select a USB joystick. Open **Map controller…** to assign axes and buttons. Each row has a **Learn** button. For an analog axis, click Learn and move in the requested direction; the app detects both the axis and its polarity. Every analog axis also has an **Invert** checkbox. For a button, Learn captures the next new press. Use **Off** for an unassigned control. The mapping window stops the selected camera while it captures inputs; other cameras already moving continue.
4. Switching cameras leaves the previous camera moving. A small, deliberate pan, tilt, or zoom change takes control of the selected camera from the stick's position at selection; a stationary stick leaves existing motion alone. Moving the stick to neutral stops the selected camera's prior motion. Each moving preview shows **MOVING**. Map separate joystick buttons for **Stop selected**, **Stop camera 1–4**, and **Stop all**. On screen, **STOP CAM** and **Ctrl+Space** stop the selected camera, each tile's **■** stops that camera, and **STOP ALL** stops every camera. A joystick disconnect stops the selected camera. Closing the app stops all cameras.

The toolbar can **hide buttons**, **hide the camera sidebar**, and **show or hide empty camera slots**. Unconfigured slots start hidden. These view choices are saved in the local profile. The toolbar also keeps **Map controller…** and the active camera name available when the sidebar and controls are hidden. With two cameras, the previews rearrange to use the available width and height.

### SimTask FarmStick X defaults

The app recognizes this stick and maps the mini-stick vertical axis to zoom and the main Z twist to PTZ speed. Centered Z uses the speed values shown in the main window. The orange wheel's up/down signals differ between **Drive** and **Work** modes: either mode moves an orange pending selection, and pressing the wheel inward confirms it. The selected camera remains in control until confirmation.

| Physical control | Action |
| --- | --- |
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

## Run checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
